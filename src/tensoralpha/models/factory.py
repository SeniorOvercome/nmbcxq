# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Model factory used by artifacts and research profiles."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch import nn

from tensoralpha.models.lstm import AttentionLSTMRanker, LSTMRanker, SequenceRankerConfig
from tensoralpha.models.towers import (
    FeatureTowerLayout,
    FiLMFeatureTowerConfig,
    FiLMFeatureTowerRanker,
)
from tensoralpha.models.transformer import TransformerConfig, TransformerRanker


def create_ranker(name: str, config: Mapping[str, Any]) -> nn.Module:
    """Create a public ranker from serializable artifact/profile metadata."""

    values = dict(config)
    if name == "transformer":
        return TransformerRanker(TransformerConfig(**values))
    if name == "lstm":
        return LSTMRanker(SequenceRankerConfig(**values))
    if name == "attention_lstm":
        return AttentionLSTMRanker(SequenceRankerConfig(**values))
    if name == "film_tower":
        widths = tuple(values.get("tower_widths", ()))
        if not widths:
            raise ValueError("film_tower config must include tower_widths")
        values["tower_widths"] = widths
        return FiLMFeatureTowerRanker(FiLMFeatureTowerConfig(**values), FeatureTowerLayout(widths))
    raise ValueError(f"unknown ranker model: {name}")
