"""Public LSTM sequence rankers sharing the Transformer score contract."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True, slots=True)
class SequenceRankerConfig:
    input_dim: int
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.input_dim < 1 or self.hidden_dim < 1 or self.num_layers < 1:
            raise ValueError("input_dim, hidden_dim, and num_layers must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


class _BaseLSTMRanker(nn.Module):
    def __init__(self, config: SequenceRankerConfig):
        super().__init__()
        self.config = config
        self.encoder = nn.LSTM(
            input_size=config.input_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(config.dropout)
        self.head = nn.Linear(config.hidden_dim, 1)

    def _validate(self, features: torch.Tensor) -> None:
        if features.ndim != 3:
            raise ValueError("features must have shape [batch, sequence, input_dim]")
        if features.shape[-1] != self.config.input_dim:
            raise ValueError(
                f"expected input_dim={self.config.input_dim}, got {features.shape[-1]}"
            )


class LSTMRanker(_BaseLSTMRanker):
    model_name = "lstm"

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        self._validate(features)
        encoded, _ = self.encoder(features)
        return self.head(self.dropout(encoded[:, -1])).squeeze(-1)


class AttentionLSTMRanker(_BaseLSTMRanker):
    model_name = "attention_lstm"

    def __init__(self, config: SequenceRankerConfig):
        super().__init__(config)
        self.attention = nn.Linear(config.hidden_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        self._validate(features)
        encoded, _ = self.encoder(features)
        weights = torch.softmax(self.attention(encoded).squeeze(-1), dim=1)
        pooled = (encoded * weights.unsqueeze(-1)).sum(dim=1)
        return self.head(self.dropout(pooled)).squeeze(-1)
