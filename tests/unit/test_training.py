# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def _featured_panel(days: int = 18) -> pd.DataFrame:
    rows = []
    for symbol_index, symbol in enumerate(["DEMO0001", "DEMO0002"]):
        for day_index, date in enumerate(pd.bdate_range("2024-01-02", periods=days)):
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "feature_a": float(day_index),
                    "feature_b": float(symbol_index),
                    "target_rank": float((day_index + symbol_index) % 2),
                }
            )
    return pd.DataFrame(rows)


def test_sequence_dataset_never_crosses_symbol_boundaries():
    from tensoralpha.training import PanelSequenceDataset

    dataset = PanelSequenceDataset(
        _featured_panel(),
        feature_names=["feature_a", "feature_b"],
        target_name="target_rank",
        sequence_length=5,
    )

    features, target, metadata = dataset[0]

    assert features.shape == (5, 2)
    assert target.ndim == 0
    assert metadata.symbol == "DEMO0001"
    assert torch.equal(features[:, 1], torch.zeros(5))


def test_sequence_dataset_keeps_full_session_history_when_only_signal_days_are_eligible():
    from tensoralpha.training import PanelSequenceDataset

    panel = _featured_panel(days=6)
    panel["training_eligible"] = True
    panel.loc[
        (panel["symbol"] == "DEMO0001") & (panel["date"] == pd.Timestamp("2024-01-04")),
        "training_eligible",
    ] = False
    dataset = PanelSequenceDataset(
        panel,
        feature_names=["feature_a", "feature_b"],
        target_name="target_rank",
        sequence_length=3,
        sample_mask_name="training_eligible",
    )

    first = next(
        features
        for features, _, metadata in (dataset[index] for index in range(len(dataset)))
        if metadata.symbol == "DEMO0001" and metadata.date == pd.Timestamp("2024-01-05")
    )
    torch.testing.assert_close(first[:, 0], torch.tensor([1.0, 2.0, 3.0]))


def test_trainer_fits_and_predicts_cpu_sequences():
    from tensoralpha.models import TransformerConfig, TransformerRanker
    from tensoralpha.training import ModelTrainer, PanelSequenceDataset, TrainingConfig

    torch.manual_seed(7)
    dataset = PanelSequenceDataset(
        _featured_panel(),
        feature_names=["feature_a", "feature_b"],
        target_name="target_rank",
        sequence_length=5,
    )
    model = TransformerRanker(
        TransformerConfig(
            input_dim=2,
            d_model=8,
            nhead=2,
            num_layers=1,
            dim_feedforward=16,
            dropout=0.0,
        )
    )
    trainer = ModelTrainer(model, TrainingConfig(epochs=1, batch_size=8, device="cpu"))

    history = trainer.fit(dataset)
    predictions = trainer.predict(dataset)

    assert len(history) == 1
    assert np.isfinite(history[0].loss)
    assert predictions.shape == (len(dataset),)
    assert np.isfinite(predictions).all()


def test_trainer_supports_date_grouped_rank_ic_training():
    from tensoralpha.models import TransformerConfig, TransformerRanker
    from tensoralpha.training import ModelTrainer, PanelSequenceDataset, TrainingConfig

    dataset = PanelSequenceDataset(
        _featured_panel(),
        feature_names=["feature_a", "feature_b"],
        target_name="target_rank",
        sequence_length=5,
    )
    model = TransformerRanker(
        TransformerConfig(input_dim=2, d_model=8, nhead=2, num_layers=1, dim_feedforward=16)
    )
    history = ModelTrainer(
        model,
        TrainingConfig(epochs=1, device="cpu", objective="rank_ic", group_by_date=True),
    ).fit(dataset)

    assert len(history) == 1
    assert np.isfinite(history[0].loss)


def test_rank_objective_prediction_preserves_symbol_major_dataset_order():
    from torch import nn

    from tensoralpha.training import ModelTrainer, PanelSequenceDataset, TrainingConfig

    class LastFeatureScore(nn.Module):
        def forward(self, features):
            return features[:, -1, 0]

    panel = _featured_panel(days=6)
    panel.loc[panel["symbol"] == "DEMO0001", "feature_a"] += 10.0
    panel.loc[panel["symbol"] == "DEMO0002", "feature_a"] += 100.0
    dataset = PanelSequenceDataset(
        panel,
        feature_names=["feature_a", "feature_b"],
        target_name="target_rank",
        sequence_length=2,
    )

    predictions = ModelTrainer(
        LastFeatureScore(), TrainingConfig(objective="rank_ic", group_by_date=True, device="cpu")
    ).predict(dataset)
    expected = np.array([dataset[index][0][-1, 0].item() for index in range(len(dataset))])

    np.testing.assert_allclose(predictions, expected)


def test_date_grouped_training_accepts_liquidity_weights():
    from tensoralpha.models import TransformerConfig, TransformerRanker
    from tensoralpha.training import (
        ModelTrainer,
        PanelSequenceDataset,
        TrainingConfig,
        liquidity_sample_weights,
    )

    panel = _featured_panel()
    panel["amount"] = np.arange(len(panel), dtype=float) + 1.0
    dataset = PanelSequenceDataset(
        panel,
        feature_names=["feature_a", "feature_b"],
        target_name="target_rank",
        sequence_length=5,
    )
    model = TransformerRanker(
        TransformerConfig(input_dim=2, d_model=8, nhead=2, num_layers=1, dim_feedforward=16)
    )

    history = ModelTrainer(
        model,
        TrainingConfig(epochs=1, device="cpu", objective="rank_ic", group_by_date=True),
    ).fit(dataset, sample_weights=liquidity_sample_weights(dataset, panel))

    assert len(history) == 1


def test_early_stopping_restores_lowest_validation_state():
    from torch import nn

    from tensoralpha.training import ModelTrainer, PanelSequenceDataset, TrainingConfig

    class ScalarRanker(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.5))

        def forward(self, features):
            return features[:, -1, 0] * self.weight

    dataset = PanelSequenceDataset(
        _featured_panel(),
        feature_names=["feature_a", "feature_b"],
        target_name="target_rank",
        sequence_length=5,
    )
    model = ScalarRanker()
    trainer = ModelTrainer(
        model,
        TrainingConfig(epochs=3, device="cpu", early_stopping_patience=1, learning_rate=0.1),
    )
    validation_states: list[torch.Tensor] = []

    def evaluate_with_worsening_score(_):
        validation_states.append(model.weight.detach().clone())
        return float(len(validation_states))

    trainer.evaluate = evaluate_with_worsening_score
    history = trainer.fit(dataset, validation_dataset=dataset)

    assert len(history) == 2
    torch.testing.assert_close(model.weight, validation_states[0])


def test_model_artifact_round_trip_preserves_predictions(tmp_path: Path):
    from tensoralpha.inference import ModelArtifact
    from tensoralpha.models import TransformerConfig, TransformerRanker

    torch.manual_seed(11)
    model = TransformerRanker(
        TransformerConfig(
            input_dim=2,
            d_model=8,
            nhead=2,
            num_layers=1,
            dim_feedforward=16,
            dropout=0.0,
        )
    ).eval()
    features = torch.randn(4, 6, 2)
    expected = model(features).detach()

    artifact = ModelArtifact.save(
        tmp_path / "model",
        model,
        feature_names=["feature_a", "feature_b"],
        sequence_length=6,
    )
    restored, metadata = artifact.load()

    torch.testing.assert_close(restored(features), expected)
    assert metadata.feature_names == ["feature_a", "feature_b"]
    assert metadata.sequence_length == 6


def test_legacy_transformer_artifact_without_model_name_still_loads(tmp_path: Path):
    import json

    from tensoralpha.inference import ModelArtifact
    from tensoralpha.models import TransformerConfig, TransformerRanker

    model = TransformerRanker(
        TransformerConfig(input_dim=2, d_model=8, nhead=2, num_layers=1, dim_feedforward=16)
    )
    artifact = ModelArtifact.save(
        tmp_path / "legacy",
        model,
        feature_names=["feature_a", "feature_b"],
        sequence_length=5,
    )
    metadata_path = artifact.directory / "metadata.json"
    raw = json.loads(metadata_path.read_text(encoding="utf-8"))
    raw.pop("model_name")
    metadata_path.write_text(json.dumps(raw), encoding="utf-8")

    _, metadata = artifact.load()

    assert metadata.model_name == "transformer"
