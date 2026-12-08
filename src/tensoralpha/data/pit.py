"""Provider-neutral point-in-time records and tradable-universe decisions."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

from tensoralpha.data.panel import DataValidationError, validate_panel

PIT_REQUIRED_COLUMNS = ("symbol", "available_at")


def _session_dates(values: pd.Series, column: str) -> pd.Series:
    result = pd.to_datetime(values, errors="coerce")
    if result.isna().any():
        raise DataValidationError(f"PIT column {column!r} contains invalid dates")
    return result.dt.normalize()


def validate_pit_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate immutable vendor facts by their earliest public availability."""

    if not isinstance(frame, pd.DataFrame):
        raise DataValidationError("PIT frame must be a pandas DataFrame")
    missing = set(PIT_REQUIRED_COLUMNS).difference(frame.columns)
    if missing:
        raise DataValidationError(f"PIT frame missing columns: {sorted(missing)}")
    result = frame.copy()
    result["symbol"] = result["symbol"].astype(str).str.strip()
    if result["symbol"].eq("").any():
        raise DataValidationError("PIT frame contains empty symbols")
    result["available_at"] = _session_dates(result["available_at"], "available_at")
    if "event_date" not in result.columns:
        result["event_date"] = result["available_at"]
    else:
        result["event_date"] = _session_dates(result["event_date"], "event_date")
    if result.duplicated(["symbol", "available_at"]).any():
        raise DataValidationError("PIT frame contains duplicate symbol/available_at versions")
    return result.sort_values(["symbol", "available_at"], kind="stable").reset_index(drop=True)


def asof_join(
    market: pd.DataFrame,
    facts: pd.DataFrame,
    *,
    columns: Iterable[str] | None = None,
    availability_column: str = "pit_available_at",
) -> pd.DataFrame:
    """Attach only facts already public at each market session.

    The join is intentionally left-sided: a market row remains present when no
    point-in-time fact is available. `event_date` is retained only when it is
    explicitly requested, which prevents accidental feature use of event time
    instead of availability time.
    """

    market_frame = validate_panel(market)
    fact_frame = validate_pit_frame(facts)
    available = [
        column for column in fact_frame.columns if column not in {"symbol", "available_at"}
    ]
    selected = (
        list(columns)
        if columns is not None
        else [column for column in available if column != "event_date"]
    )
    missing = set(selected).difference(fact_frame.columns)
    if missing:
        raise DataValidationError(f"PIT join columns are unavailable: {sorted(missing)}")
    collisions = set(selected).intersection(market_frame.columns)
    if collisions:
        raise DataValidationError(
            f"PIT join columns collide with market fields: {sorted(collisions)}"
        )

    if availability_column in market_frame.columns or availability_column in selected:
        raise DataValidationError(f"PIT availability column collides: {availability_column}")

    left = market_frame.sort_values(["date", "symbol"], kind="stable")
    right = fact_frame[["symbol", "available_at", *selected]].sort_values(
        ["available_at", "symbol"], kind="stable"
    )
    result = pd.merge_asof(
        left,
        right,
        left_on="date",
        right_on="available_at",
        by="symbol",
        direction="backward",
        allow_exact_matches=True,
    ).rename(columns={"available_at": availability_column})
    return result.sort_values(["date", "symbol"], kind="stable").reset_index(drop=True)


def _truthy(value: object) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "st", "*st"}
    return bool(value)


@dataclass(frozen=True, slots=True)
class TradableUniverse:
    """Evaluate public trading eligibility with an audit-ready reason column."""

    exclude_st: bool = True
    exclude_suspended: bool = True
    require_positive_volume: bool = True

    def evaluate(self, market: pd.DataFrame, as_of: str | pd.Timestamp) -> pd.DataFrame:
        day = pd.Timestamp(as_of).normalize()
        return (
            self.evaluate_panel(market)
            .loc[lambda frame: frame["date"] == day]
            .reset_index(drop=True)
        )

    def evaluate_panel(self, market: pd.DataFrame) -> pd.DataFrame:
        """Evaluate all sessions in one pass for use by research preparation.

        The returned audit table intentionally contains one row for every
        known symbol/session pair, including absent market rows.  This avoids
        repeated full-panel validation and historical scans in the CLI.
        """

        panel = validate_panel(market)
        dates = pd.Index(panel["date"].unique()).sort_values()
        symbols = pd.Index(panel["symbol"].astype(str).unique()).sort_values()
        index = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        rows = panel.set_index(["date", "symbol"])
        current = rows.reindex(index)
        has_market_row = index.isin(rows.index)
        result = index.to_frame(index=False)

        listing = self._listing_dates(panel, "listing_date", minimum=True).reindex(symbols)
        delisting = self._listing_dates(panel, "delisting_date", minimum=False).reindex(symbols)
        listing_by_row = result["symbol"].map(listing)
        delisting_by_row = result["symbol"].map(delisting)
        reason = pd.Series(None, index=result.index, dtype="object")
        current_st = (
            current["is_st"].map(_truthy).to_numpy()
            if "is_st" in current
            else pd.Series(False, index=result.index).to_numpy()
        )
        current_suspended = (
            current["suspended"].map(_truthy).to_numpy()
            if "suspended" in current
            else pd.Series(False, index=result.index).to_numpy()
        )
        current_volume = pd.to_numeric(current["volume"], errors="coerce").to_numpy()
        present = pd.Series(has_market_row, index=result.index)

        if self.exclude_st:
            reason.loc[present & current_st] = "st"
        reason.loc[reason.isna() & listing_by_row.notna() & (listing_by_row > result["date"])] = (
            "not_listed"
        )
        reason.loc[
            reason.isna() & delisting_by_row.notna() & (delisting_by_row <= result["date"])
        ] = "delisted"
        if self.exclude_suspended:
            reason.loc[reason.isna() & ~present] = "no_market_row"
            reason.loc[reason.isna() & present & current_suspended] = "suspended"
        if self.require_positive_volume:
            reason.loc[reason.isna() & present & (current_volume <= 0)] = "no_volume"
        result["eligible"] = reason.isna()
        result["exclusion_reason"] = reason.where(reason.notna(), None)
        return result

    @staticmethod
    def _listing_dates(panel: pd.DataFrame, column: str, *, minimum: bool) -> pd.Series:
        if column not in panel.columns:
            return pd.Series(dtype="datetime64[ns]")
        values = pd.to_datetime(panel[column], errors="coerce")
        grouped = values.groupby(panel["symbol"].astype(str), sort=False)
        return grouped.min() if minimum else grouped.max()
