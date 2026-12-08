# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Ordered, fingerprinted feature-pack registration."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

FeatureBuilder = Callable[[pd.DataFrame], pd.DataFrame]
_NORMALIZATION_MODES = {"none", "rank", "mad_z"}


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """A feature pack's ordered public contract."""

    name: str
    feature_names: tuple[str, ...]
    normalizations: tuple[tuple[str, str], ...]
    formula_version: str

    def __post_init__(self) -> None:
        if not self.formula_version or not self.formula_version.strip():
            raise ValueError("formula_version must be non-empty")

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            {
                "name": self.name,
                "feature_names": self.feature_names,
                "normalizations": self.normalizations,
                "formula_version": self.formula_version,
            },
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _mad_z(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    finite = numeric[np.isfinite(numeric)]
    if finite.empty:
        return pd.Series(0.0, index=values.index, dtype="float64")
    lower, upper = finite.quantile([0.01, 0.99])
    clipped = numeric.clip(lower=float(lower), upper=float(upper))
    median = float(clipped.median())
    scale = 1.4826 * float((clipped - median).abs().median())
    if not np.isfinite(scale) or scale < 1e-12:
        return pd.Series(0.0, index=values.index, dtype="float64")
    return ((clipped - median) / scale).clip(-5.0, 5.0)


def _normalize(frame: pd.DataFrame, column: str, mode: str) -> pd.Series:
    values = pd.to_numeric(frame[column], errors="coerce")
    if mode == "none":
        return values
    if mode == "rank":
        return (
            frame.assign(_value=values)
            .groupby("date", sort=False)["_value"]
            .rank(pct=True, method="average")
            * 2.0
            - 1.0
        )
    if mode == "mad_z":
        return frame.assign(_value=values).groupby("date", sort=False)["_value"].transform(_mad_z)
    raise ValueError(f"unsupported feature normalization: {mode}")


class FeatureRegistry:
    """Registry that prevents accidental feature-order and name drift."""

    def __init__(self):
        self._entries: dict[str, tuple[FeatureSpec, FeatureBuilder]] = {}

    def register(
        self,
        name: str,
        feature_names: tuple[str, ...],
        normalizations: Mapping[str, str],
        builder: FeatureBuilder,
        *,
        formula_version: str,
    ) -> FeatureSpec:
        if not name or not name.strip():
            raise ValueError("feature pack name must be non-empty")
        if name in self._entries:
            raise ValueError(f"feature pack {name!r} is already registered")
        ordered = tuple(feature_names)
        if not ordered or len(set(ordered)) != len(ordered):
            raise ValueError("feature names must be non-empty and unique")
        if set(normalizations) != set(ordered):
            raise ValueError("normalizations must name exactly the feature names")
        if any(mode not in _NORMALIZATION_MODES for mode in normalizations.values()):
            raise ValueError(f"normalization must be one of {sorted(_NORMALIZATION_MODES)}")
        spec = FeatureSpec(
            name,
            ordered,
            tuple((column, normalizations[column]) for column in ordered),
            formula_version,
        )
        self._entries[name] = (spec, builder)
        return spec

    def get(self, name: str) -> FeatureSpec:
        try:
            return self._entries[name][0]
        except KeyError as error:
            raise KeyError(f"unknown feature pack: {name}") from error

    def transform(self, name: str, panel: pd.DataFrame) -> tuple[pd.DataFrame, FeatureSpec]:
        try:
            spec, builder = self._entries[name]
        except KeyError as error:
            raise KeyError(f"unknown feature pack: {name}") from error
        result = builder(panel.copy())
        missing = set(spec.feature_names).difference(result.columns)
        if missing:
            raise ValueError(f"feature builder did not produce: {sorted(missing)}")
        for column, mode in spec.normalizations:
            result[column] = _normalize(result, column, mode)
        result.loc[:, list(spec.feature_names)] = (
            result.loc[:, list(spec.feature_names)]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .astype("float32")
        )
        return result, spec
