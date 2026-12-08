"""Explicit feature-tower FiLM ranker for heterogeneous factor groups."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import torch
from torch import nn


@dataclass(frozen=True, slots=True)
class FeatureTowerLayout:
    widths: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.widths) < 2 or any(width < 1 for width in self.widths):
            raise ValueError("feature tower layout requires at least two positive widths")

    @property
    def input_dim(self) -> int:
        return sum(self.widths)


@dataclass(frozen=True, slots=True)
class FiLMFeatureTowerConfig:
    input_dim: int
    hidden_dim: int = 128
    dropout: float = 0.1
    tower_widths: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.input_dim < 1 or self.hidden_dim < 1:
            raise ValueError("input_dim and hidden_dim must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    def to_dict(self) -> dict[str, int | float | tuple[int, ...]]:
        return asdict(self)


class FiLMFeatureTowerRanker(nn.Module):
    model_name = "film_tower"

    def __init__(self, config: FiLMFeatureTowerConfig, layout: FeatureTowerLayout):
        super().__init__()
        if layout.input_dim != config.input_dim:
            raise ValueError("feature tower layout must sum to config.input_dim")
        if config.tower_widths and config.tower_widths != layout.widths:
            raise ValueError("config tower_widths must match the feature tower layout")
        self.config = replace(config, tower_widths=layout.widths)
        self.layout = layout
        self.towers = nn.ModuleList(
            [nn.Linear(width, config.hidden_dim) for width in layout.widths]
        )
        self.context = nn.Linear(layout.widths[-1], config.hidden_dim)
        self.gamma = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.beta = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.temporal = nn.GRU(config.hidden_dim, config.hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(config.dropout)
        self.head = nn.Linear(config.hidden_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3:
            raise ValueError("features must have shape [batch, sequence, input_dim]")
        if features.shape[-1] != self.config.input_dim:
            raise ValueError(
                f"expected input_dim={self.config.input_dim}, got {features.shape[-1]}"
            )
        start = 0
        encoded_towers = []
        for width, tower in zip(self.layout.widths, self.towers, strict=True):
            encoded_towers.append(tower(features[:, :, start : start + width]))
            start += width
        encoded = torch.stack(encoded_towers, dim=0).mean(dim=0)
        context_start = self.config.input_dim - self.layout.widths[-1]
        context = torch.tanh(self.context(features[:, -1, context_start:]))
        gamma = 1.0 + self.gamma(context).unsqueeze(1)
        beta = self.beta(context).unsqueeze(1)
        conditioned, _ = self.temporal(gamma * encoded + beta)
        return self.head(self.dropout(conditioned[:, -1])).squeeze(-1)
