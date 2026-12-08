# free signals: https://194-242-56-10.sslip.io/m/gh
"""Causal cross-sectional return targets for research profiles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tensoralpha.data import validate_panel
from tensoralpha.features.sessions import future_session_values


@dataclass(frozen=True, slots=True)
class TargetSpec:
    """A target defined by execution-aligned holding horizons."""

    horizons: tuple[int, ...] = (1,)
    neutralize_columns: tuple[str, ...] = ()
    target_column: str = "target_rank"

    def __post_init__(self) -> None:
        if not self.horizons or any(
            not isinstance(value, int) or value < 1 for value in self.horizons
        ):
            raise ValueError("horizons must contain positive integers")
        if len(set(self.horizons)) != len(self.horizons):
            raise ValueError("horizons must be unique")
        if not self.target_column:
            raise ValueError("target_column must be non-empty")

    @property
    def purge_days(self) -> int:
        return max(self.horizons) + 1

    def to_dict(self) -> dict[str, object]:
        return {
            "horizons": list(self.horizons),
            "neutralize_columns": list(self.neutralize_columns),
            "target_column": self.target_column,
            "purge_days": self.purge_days,
            "alignment": "signal_t_close_to_entry_t_plus_1_close",
        }

    def build(self, panel: pd.DataFrame) -> pd.DataFrame:
        result = validate_panel(panel)
        returns: list[str] = []
        for horizon in self.horizons:
            entry = future_session_values(result, result["close"], 1)
            exit_price = future_session_values(result, result["close"], horizon + 1)
            column = f"forward_return_h{horizon}"
            result[column] = exit_price / entry - 1.0
            returns.append(column)
        result["target_return_raw"] = result[returns].mean(axis=1, skipna=False)
        result["target_return"] = self._neutralize(result, result["target_return_raw"])
        result[self.target_column] = result.groupby("date", sort=False)["target_return"].rank(
            pct=True, method="average"
        )
        return result

    def _neutralize(self, frame: pd.DataFrame, values: pd.Series) -> pd.Series:
        if not self.neutralize_columns:
            return values
        missing = set(self.neutralize_columns).difference(frame.columns)
        if missing:
            raise ValueError(f"target neutralization columns are unavailable: {sorted(missing)}")
        result = pd.Series(np.nan, index=values.index, dtype="float64")
        for _, positions in frame.groupby("date", sort=False).groups.items():
            index = pd.Index(positions)
            y = pd.to_numeric(values.loc[index], errors="coerce").to_numpy(dtype=float)
            x = (
                frame.loc[index, list(self.neutralize_columns)]
                .apply(pd.to_numeric, errors="coerce")
                .to_numpy(dtype=float)
            )
            valid = np.isfinite(y) & np.isfinite(x).all(axis=1)
            design = np.column_stack([np.ones(valid.sum()), x[valid]])
            minimum_observations = x.shape[1] + 2
            if (
                valid.sum() < minimum_observations
                or np.linalg.matrix_rank(design) < design.shape[1]
            ):
                continue
            coefficients, *_ = np.linalg.lstsq(design, y[valid], rcond=None)
            residuals = y[valid] - design @ coefficients
            result.loc[index[valid]] = residuals
        return result
