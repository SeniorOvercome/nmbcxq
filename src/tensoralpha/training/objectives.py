# free signals: https://194-242-56-10.sslip.io/m/gh
"""Differentiable objectives for daily cross-sectional ranking."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as functional


def _groups(values: torch.Tensor, group_sizes: Sequence[int] | None) -> list[torch.Tensor]:
    sizes = list(group_sizes) if group_sizes is not None else [len(values)]
    if not sizes or any(size < 1 for size in sizes) or sum(sizes) != len(values):
        raise ValueError("group_sizes must partition the prediction vector")
    groups: list[torch.Tensor] = []
    offset = 0
    for size in sizes:
        groups.append(values[offset : offset + size])
        offset += size
    return groups


def _soft_rank(values: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if len(values) < 2:
        return torch.ones_like(values)
    pairwise = torch.sigmoid((values.unsqueeze(0) - values.unsqueeze(1)) / temperature)
    return 1.0 + pairwise.sum(dim=1) - 0.5


def _correlation(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left = left - left.mean()
    right = right - right.mean()
    denominator = left.square().sum().sqrt() * right.square().sum().sqrt()
    if float(denominator.detach()) < 1e-12:
        return left.new_zeros(())
    return (left * right).sum() / denominator


def _weighted_correlation(
    left: torch.Tensor, right: torch.Tensor, weights: torch.Tensor | None
) -> torch.Tensor:
    if weights is None:
        return _correlation(left, right)
    normalized = weights / weights.sum().clamp_min(torch.finfo(weights.dtype).eps)
    left = left - (normalized * left).sum()
    right = right - (normalized * right).sum()
    denominator = (normalized * left.square()).sum().sqrt() * (
        normalized * right.square()
    ).sum().sqrt()
    if float(denominator.detach()) < 1e-12:
        return left.new_zeros(())
    return (normalized * left * right).sum() / denominator


class RankingObjective(nn.Module, ABC):
    """Loss interface that receives contiguous target-date group sizes."""

    @abstractmethod
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        group_sizes: Sequence[int] | None = None,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor: ...


class MSEObjective(RankingObjective):
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        group_sizes: Sequence[int] | None = None,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del group_sizes
        if sample_weights is None:
            return functional.mse_loss(predictions, targets)
        return (
            sample_weights * (predictions - targets).square()
        ).sum() / sample_weights.sum().clamp_min(torch.finfo(predictions.dtype).eps)


class RankICObjective(RankingObjective):
    def __init__(self, temperature: float = 0.2):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        group_sizes: Sequence[int] | None = None,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        losses = []
        score_groups = _groups(predictions, group_sizes)
        target_groups = _groups(targets, group_sizes)
        weights = (
            _groups(sample_weights, group_sizes)
            if sample_weights is not None
            else [None] * len(score_groups)
        )
        for score_group, target_group, weight_group in zip(
            score_groups, target_groups, weights, strict=True
        ):
            if len(score_group) > 1:
                losses.append(
                    -_weighted_correlation(
                        _soft_rank(score_group, self.temperature),
                        _soft_rank(target_group, self.temperature),
                        weight_group,
                    )
                )
        return torch.stack(losses).mean() if losses else predictions.new_zeros(())


class ApproxNDCGObjective(RankingObjective):
    def __init__(self, temperature: float = 0.2):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        group_sizes: Sequence[int] | None = None,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        losses = []
        score_groups = _groups(predictions, group_sizes)
        target_groups = _groups(targets, group_sizes)
        weights = (
            _groups(sample_weights, group_sizes)
            if sample_weights is not None
            else [None] * len(score_groups)
        )
        for score_group, target_group, weight_group in zip(
            score_groups, target_groups, weights, strict=True
        ):
            if len(score_group) < 2:
                continue
            gain = torch.pow(2.0, target_group.clamp_min(0.0)) - 1.0
            if weight_group is not None:
                gain = gain * weight_group
            approximate_rank = _soft_rank(score_group, self.temperature)
            dcg = (gain / torch.log2(approximate_rank + 1.0)).sum()
            ideal_gain = gain.sort(descending=True).values
            positions = torch.arange(
                len(score_group), device=predictions.device, dtype=predictions.dtype
            )
            ideal_dcg = (ideal_gain / torch.log2(positions + 2.0)).sum()
            if float(ideal_dcg.detach()) > 1e-12:
                losses.append(1.0 - dcg / ideal_dcg)
        return torch.stack(losses).mean() if losses else predictions.new_zeros(())


class CompositeObjective(RankingObjective):
    def __init__(self, ndcg_weight: float = 0.5, temperature: float = 0.2):
        super().__init__()
        if not 0.0 <= ndcg_weight <= 1.0:
            raise ValueError("ndcg_weight must be in [0, 1]")
        self.ndcg_weight = ndcg_weight
        self.ndcg = ApproxNDCGObjective(temperature)
        self.rank_ic = RankICObjective(temperature)

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        group_sizes: Sequence[int] | None = None,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.ndcg_weight * self.ndcg(predictions, targets, group_sizes, sample_weights) + (
            1.0 - self.ndcg_weight
        ) * self.rank_ic(predictions, targets, group_sizes, sample_weights)


class TopNAsymmetricObjective(RankingObjective):
    def __init__(self, top_fraction: float = 0.2, high_weight: float = 2.0):
        super().__init__()
        if not 0.0 < top_fraction <= 1.0 or high_weight < 1.0:
            raise ValueError("top_fraction must be in (0, 1] and high_weight must be >= 1")
        self.top_fraction = top_fraction
        self.high_weight = high_weight

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        group_sizes: Sequence[int] | None = None,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        losses = []
        score_groups = _groups(predictions, group_sizes)
        target_groups = _groups(targets, group_sizes)
        weights = (
            _groups(sample_weights, group_sizes)
            if sample_weights is not None
            else [None] * len(score_groups)
        )
        for score_group, target_group, weight_group in zip(
            score_groups, target_groups, weights, strict=True
        ):
            threshold = torch.quantile(target_group.detach(), 1.0 - self.top_fraction)
            weights = torch.where(target_group >= threshold, self.high_weight, 1.0)
            if weight_group is not None:
                weights = weights * weight_group
            losses.append((weights * (score_group - target_group).square()).mean())
        return torch.stack(losses).mean()


def build_objective(name: str, **kwargs: float) -> RankingObjective:
    builders = {
        "mse": MSEObjective,
        "rank_ic": RankICObjective,
        "ndcg": ApproxNDCGObjective,
        "ic_ndcg": CompositeObjective,
        "topn_asymmetric": TopNAsymmetricObjective,
    }
    try:
        return builders[name](**kwargs)
    except KeyError as error:
        raise ValueError(f"unknown training objective: {name}") from error
