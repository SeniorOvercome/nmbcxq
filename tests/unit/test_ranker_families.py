from pathlib import Path

import pytest
import torch


def test_lstm_and_attention_rankers_follow_common_sequence_score_contract():
    from tensoralpha.models import AttentionLSTMRanker, LSTMRanker, SequenceRankerConfig

    config = SequenceRankerConfig(input_dim=4, hidden_dim=8, num_layers=1, dropout=0.0)
    features = torch.randn(3, 5, 4)

    for model in [LSTMRanker(config), AttentionLSTMRanker(config)]:
        scores = model(features)
        assert scores.shape == (3,)
        assert torch.isfinite(scores).all()


def test_film_ranker_rejects_layout_that_does_not_partition_input_width():
    from tensoralpha.models import (
        FeatureTowerLayout,
        FiLMFeatureTowerConfig,
        FiLMFeatureTowerRanker,
    )

    with pytest.raises(ValueError, match="input_dim"):
        FiLMFeatureTowerRanker(
            FiLMFeatureTowerConfig(input_dim=6, hidden_dim=8, dropout=0.0),
            FeatureTowerLayout((2, 3)),
        )


def test_model_factory_and_artifact_round_trip_restore_lstm(tmp_path: Path):
    from tensoralpha.inference import ModelArtifact
    from tensoralpha.models import create_ranker

    model = create_ranker(
        "lstm",
        {"input_dim": 3, "hidden_dim": 6, "num_layers": 1, "dropout": 0.0},
    ).eval()
    features = torch.randn(2, 4, 3)
    expected = model(features).detach()

    artifact = ModelArtifact.save(
        tmp_path / "lstm",
        model,
        feature_names=["one", "two", "three"],
        sequence_length=4,
    )
    restored, metadata = artifact.load()

    torch.testing.assert_close(restored(features), expected)
    assert metadata.model_name == "lstm"
