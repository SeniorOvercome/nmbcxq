# free signals: https://194-242-56-10.sslip.io/m/gh
"""Portable Transformer metadata and weights."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from tensoralpha.models import create_ranker


@dataclass(frozen=True, slots=True)
class ModelMetadata:
    model: dict[str, Any]
    feature_names: list[str]
    sequence_length: int
    model_name: str = "transformer"


@dataclass(frozen=True, slots=True)
class ModelArtifact:
    directory: Path

    @classmethod
    def save(
        cls,
        directory: str | Path,
        model: nn.Module,
        *,
        feature_names: list[str],
        sequence_length: int,
    ) -> ModelArtifact:
        target = Path(directory).expanduser().resolve()
        target.mkdir(parents=True, exist_ok=True)
        if not hasattr(model, "config") or not hasattr(model.config, "to_dict"):
            raise TypeError("model must expose a serializable config")
        model_name = getattr(model, "model_name", None)
        if not isinstance(model_name, str) or not model_name:
            raise TypeError("model must expose a non-empty model_name")
        metadata = ModelMetadata(
            model=model.config.to_dict(),
            feature_names=list(feature_names),
            sequence_length=int(sequence_length),
            model_name=model_name,
        )
        metadata_path = target / "metadata.json"
        metadata_tmp = target / "metadata.json.tmp"
        metadata_tmp.write_text(
            json.dumps(asdict(metadata), indent=2, sort_keys=True), encoding="utf-8"
        )
        os.replace(metadata_tmp, metadata_path)
        weights_tmp = target / "weights.pt.tmp"
        torch.save(model.state_dict(), weights_tmp)
        os.replace(weights_tmp, target / "weights.pt")
        return cls(target)

    def load(self, device: str = "cpu") -> tuple[nn.Module, ModelMetadata]:
        raw = json.loads((self.directory / "metadata.json").read_text(encoding="utf-8"))
        metadata = ModelMetadata(
            model=raw["model"],
            feature_names=list(raw["feature_names"]),
            sequence_length=int(raw["sequence_length"]),
            model_name=str(raw.get("model_name", "transformer")),
        )
        model = create_ranker(metadata.model_name, metadata.model)
        state = torch.load(self.directory / "weights.pt", map_location=device, weights_only=True)
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        return model, metadata
