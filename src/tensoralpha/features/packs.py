# free signals: https://194-242-56-10.sslip.io/m/gh
"""Public, past-only factor packs built from canonical and optional PIT fields."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tensoralpha.data import validate_panel
from tensoralpha.features.registry import FeatureRegistry

A_SHARE_FACTOR_NAMES = (
    "return_10d",
    "rsi_14",
    "gk_volatility_20d",
    "turnover_rank",
    "moneyflow_rank",
    "ln_circ_mv",
    "winner_rate",
    "roe_dt_rank",
    "netprofit_yoy_rank",
    "event_surprise_rank",
)

# These fields must arrive through a dated fact source instead of being copied
# into the session-market panel, where an undated historical backfill could
# make future information appear available in the past.
PIT_ONLY_FACTOR_COLUMNS = (
    "turnover_rate",
    "net_mf_amount",
    "net_mf",
    "circ_mv",
    "winner_rate",
    "roe_dt",
    "roe",
    "netprofit_yoy",
    "event_surprise",
)


def _optional_numeric(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.Series:
    for column in columns:
        if column in frame.columns:
            return pd.to_numeric(frame[column], errors="coerce")
    return pd.Series(0.0, index=frame.index, dtype="float64")


def build_a_share_factor_pack(panel: pd.DataFrame) -> pd.DataFrame:
    """Build technical, liquidity, money-flow, size, and chip factors.

    Missing optional provider fields become neutral zero rather than causing the
    public compact-data workflow to fail.
    """

    result = validate_panel(panel)
    grouped = result.groupby("symbol", sort=False, group_keys=False)
    close = result["close"]
    result["return_10d"] = grouped["close"].pct_change(10)

    delta = grouped["close"].diff()
    gains = (
        delta.clip(lower=0.0)
        .groupby(result["symbol"], sort=False)
        .transform(lambda values: values.rolling(14).mean())
    )
    losses = (
        (-delta.clip(upper=0.0))
        .groupby(result["symbol"], sort=False)
        .transform(lambda values: values.rolling(14).mean())
    )
    relative_strength = gains / losses.replace(0.0, np.nan)
    rsi = (100.0 - 100.0 / (1.0 + relative_strength)) / 50.0 - 1.0
    rsi = rsi.mask(losses.eq(0.0) & gains.gt(0.0), 1.0)
    rsi = rsi.mask(losses.eq(0.0) & gains.eq(0.0), 0.0)
    rsi = rsi.mask(gains.eq(0.0) & losses.gt(0.0), -1.0)
    result["rsi_14"] = rsi

    log_hl = np.log(result["high"] / result["low"])
    log_co = np.log(close / result["open"])
    gk_variance = 0.5 * log_hl.pow(2) - (2.0 * np.log(2.0) - 1.0) * log_co.pow(2)
    result["gk_volatility_20d"] = gk_variance.groupby(result["symbol"], sort=False).transform(
        lambda values: values.clip(lower=0.0).rolling(20).mean().pow(0.5)
    )
    result["turnover_rank"] = _optional_numeric(result, ("turnover_rate",))
    result["moneyflow_rank"] = _optional_numeric(result, ("net_mf_amount", "net_mf"))
    result["ln_circ_mv"] = np.log1p(_optional_numeric(result, ("circ_mv",)).clip(lower=0.0))
    result["winner_rate"] = _optional_numeric(result, ("winner_rate",)) / 100.0
    result["roe_dt_rank"] = _optional_numeric(result, ("roe_dt", "roe"))
    result["netprofit_yoy_rank"] = _optional_numeric(result, ("netprofit_yoy",))
    result["event_surprise_rank"] = _optional_numeric(result, ("event_surprise",))
    return result


def default_feature_registry() -> FeatureRegistry:
    registry = FeatureRegistry()
    registry.register(
        "a_share_factors",
        A_SHARE_FACTOR_NAMES,
        {
            "return_10d": "mad_z",
            "rsi_14": "none",
            "gk_volatility_20d": "mad_z",
            "turnover_rank": "rank",
            "moneyflow_rank": "rank",
            "ln_circ_mv": "mad_z",
            "winner_rate": "none",
            "roe_dt_rank": "rank",
            "netprofit_yoy_rank": "rank",
            "event_surprise_rank": "rank",
        },
        build_a_share_factor_pack,
        formula_version="a_share_factors/v1",
    )
    return registry
