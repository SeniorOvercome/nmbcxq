"""Small, deterministic CPU/GPU training loop for the public model."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from tensoralpha.training.dataset import PanelSequenceDataset
from tensoralpha.training.objectives import RankingObjective, build_objective
from tensoralpha.training.sampler import DateGroupedBatchSampler


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    epochs: int = 20
    batch_size: int = 512
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0
    device: str = "cpu"
    seed: int = 42
    objective: str = "mse"
    objective_kwargs: dict[str, float] = field(default_factory=dict)
    group_by_date: bool = False
    warmup_epochs: int = 0
    early_stopping_patience: int | None = None
    dropout_end: float | None = None
    liquidity_weighting: bool = False
    liquidity_high_weight: float = 2.0


@dataclass(frozen=True, slots=True)
class EpochMetrics:
    epoch: int
    loss: float
    validation_loss: float | None = None


def _collate(batch):
    features, targets, metadata = zip(*batch, strict=False)
    return torch.stack(features), torch.stack(targets), metadata


class ModelTrainer:
    def __init__(
        self,
        model: nn.Module,
        config: TrainingConfig | None = None,
        objective: RankingObjective | None = None,
    ):
        self.model = model
        self.config = config or TrainingConfig()
        self.device = torch.device(self.config.device)
        self.model.to(self.device)
        self.objective = objective or build_objective(
            self.config.objective, **self.config.objective_kwargs
        )
        self._initial_dropout = {
            id(module): float(module.p)
            for module in self.model.modules()
            if isinstance(module, nn.Dropout)
        }

    def _loader(
        self,
        dataset: PanelSequenceDataset,
        *,
        training: bool,
        sample_weights: np.ndarray | None = None,
    ) -> DataLoader:
        grouped = self._uses_date_groups()
        if grouped:
            return DataLoader(
                dataset,
                batch_sampler=DateGroupedBatchSampler(
                    dataset, shuffle=training, seed=self.config.seed
                ),
                collate_fn=_collate,
            )
        if sample_weights is not None:
            weights = torch.as_tensor(sample_weights, dtype=torch.double)
            if (
                weights.ndim != 1
                or len(weights) != len(dataset)
                or (weights < 0).any()
                or weights.sum() <= 0
            ):
                raise ValueError("sample_weights must be non-negative and match the dataset length")
            sampler = WeightedRandomSampler(
                weights,
                len(weights),
                replacement=True,
                generator=torch.Generator().manual_seed(self.config.seed),
            )
            return DataLoader(
                dataset, batch_size=self.config.batch_size, sampler=sampler, collate_fn=_collate
            )
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=training,
            collate_fn=_collate,
            generator=torch.Generator().manual_seed(self.config.seed) if training else None,
        )

    def _uses_date_groups(self) -> bool:
        return self.config.group_by_date or self.config.objective != "mse"

    @staticmethod
    def _validated_sample_weights(
        dataset: PanelSequenceDataset, sample_weights: np.ndarray | None
    ) -> np.ndarray | None:
        if sample_weights is None:
            return None
        weights = np.asarray(sample_weights, dtype=np.float64)
        if (
            weights.ndim != 1
            or len(weights) != len(dataset)
            or not np.isfinite(weights).all()
            or (weights < 0).any()
            or weights.sum() <= 0
        ):
            raise ValueError("sample_weights must be non-negative and match the dataset length")
        return weights

    def _prediction_loader(self, dataset: PanelSequenceDataset) -> DataLoader:
        """Iterate samples in the dataset's externally visible index order.

        Training and evaluation may group a cross-section by target date for a
        ranking objective.  OOF assembly, however, pairs scores with
        ``PanelSequenceDataset.metadata`` positionally, whose deterministic
        order is symbol-major.  Prediction must therefore never reuse a
        date-grouped loader.
        """

        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            collate_fn=_collate,
        )

    def _schedule(self, optimizer: torch.optim.Optimizer, epoch: int) -> None:
        if self.config.warmup_epochs > 0:
            scale = min(1.0, epoch / self.config.warmup_epochs)
            for group in optimizer.param_groups:
                group["lr"] = self.config.learning_rate * scale
        if self.config.dropout_end is not None and self._initial_dropout:
            if not 0.0 <= self.config.dropout_end < 1.0:
                raise ValueError("dropout_end must be in [0, 1)")
            fraction = 1.0 if self.config.epochs == 1 else (epoch - 1) / (self.config.epochs - 1)
            for module in self.model.modules():
                if isinstance(module, nn.Dropout):
                    start = self._initial_dropout[id(module)]
                    module.p = start + fraction * (self.config.dropout_end - start)

    def _loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.objective(
            predictions, targets, group_sizes=[len(targets)], sample_weights=sample_weights
        )

    def fit(
        self,
        dataset: PanelSequenceDataset,
        validation_dataset: PanelSequenceDataset | None = None,
        *,
        sample_weights: np.ndarray | None = None,
    ) -> list[EpochMetrics]:
        torch.manual_seed(self.config.seed)
        weights = self._validated_sample_weights(dataset, sample_weights)
        loader = self._loader(dataset, training=True, sample_weights=weights)
        weights_by_metadata = (
            {
                metadata: float(weight)
                for metadata, weight in zip(dataset.metadata, weights, strict=True)
            }
            if weights is not None and self._uses_date_groups()
            else None
        )
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        history: list[EpochMetrics] = []
        best_validation = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0
        for epoch in range(1, self.config.epochs + 1):
            self._schedule(optimizer, epoch)
            self.model.train()
            weighted_loss = 0.0
            sample_count = 0
            for features, targets, metadata in loader:
                features = features.to(self.device)
                targets = targets.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                predictions = self.model(features)
                batch_weights = (
                    torch.tensor(
                        [weights_by_metadata[item] for item in metadata],
                        dtype=targets.dtype,
                        device=self.device,
                    )
                    if weights_by_metadata is not None
                    else None
                )
                loss = self._loss(predictions, targets, batch_weights)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
                optimizer.step()
                weighted_loss += float(loss.detach()) * len(targets)
                sample_count += len(targets)
            validation_loss = (
                self.evaluate(validation_dataset) if validation_dataset is not None else None
            )
            history.append(EpochMetrics(epoch, weighted_loss / sample_count, validation_loss))
            if validation_loss is not None:
                if validation_loss < best_validation:
                    best_validation = validation_loss
                    best_state = copy.deepcopy(self.model.state_dict())
                    stale_epochs = 0
                elif self.config.early_stopping_patience is not None:
                    stale_epochs += 1
                    if stale_epochs >= self.config.early_stopping_patience:
                        break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return history

    def evaluate(self, dataset: PanelSequenceDataset) -> float:
        loader = self._loader(dataset, training=False)
        total = 0.0
        count = 0
        self.model.eval()
        with torch.inference_mode():
            for features, targets, _ in loader:
                loss = self._loss(self.model(features.to(self.device)), targets.to(self.device))
                total += float(loss) * len(targets)
                count += len(targets)
        return total / count

    def predict(self, dataset: PanelSequenceDataset) -> np.ndarray:
        loader = self._prediction_loader(dataset)
        self.model.eval()
        outputs: list[np.ndarray] = []
        with torch.inference_mode():
            for features, _, _ in loader:
                values = self.model(features.to(self.device)).cpu().numpy()
                outputs.append(values)
        return np.concatenate(outputs)
