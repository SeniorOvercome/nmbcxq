"""Exact global-session alignment helpers for causal research data."""

from __future__ import annotations

import pandas as pd


def future_session_values(frame: pd.DataFrame, values: pd.Series, offset: int) -> pd.Series:
    """Return a symbol's value on the exact future global trading session.

    A missing security row is deliberately returned as missing rather than
    skipped. This prevents a suspension or data gap from changing T+1/T+h
    execution semantics through a per-symbol row shift.
    """

    if offset < 1:
        raise ValueError("offset must be positive")
    dates = pd.to_datetime(frame["date"]).dt.normalize()
    sessions = pd.Index(dates.unique()).sort_values()
    positions = dates.map({session: index for index, session in enumerate(sessions)})
    future_dates = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    valid = positions.notna() & (positions + offset < len(sessions))
    future_dates.loc[valid] = sessions.take((positions.loc[valid] + offset).astype(int)).to_numpy()
    source = pd.Series(
        values.to_numpy(),
        index=pd.MultiIndex.from_arrays(
            [frame["symbol"].astype(str), dates], names=["symbol", "date"]
        ),
    )
    keys = pd.MultiIndex.from_arrays(
        [frame["symbol"].astype(str), future_dates], names=["symbol", "date"]
    )
    return pd.Series(source.reindex(keys).to_numpy(), index=frame.index)
