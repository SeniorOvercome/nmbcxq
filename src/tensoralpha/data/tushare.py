"""Optional Tushare adapter.

Tushare volume is reported in lots and amount in thousands of CNY; this
adapter converts both to shares and CNY respectively.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd

from tensoralpha.data import validate_panel
from tensoralpha.data.pit import validate_pit_frame


def _date_windows(start: pd.Timestamp, end: pd.Timestamp, days: int = 31) -> list[tuple[str, str]]:
    """Bound provider requests so a long backfill cannot be truncated by one call."""

    windows: list[tuple[str, str]] = []
    cursor = start.normalize()
    final = end.normalize()
    while cursor <= final:
        window_end = min(cursor + pd.Timedelta(days=days - 1), final)
        windows.append((cursor.strftime("%Y%m%d"), window_end.strftime("%Y%m%d")))
        cursor = window_end + pd.Timedelta(days=1)
    return windows


class TushareDailySource:
    def __init__(self, token: str, client: Any | None = None):
        if not token or not token.strip():
            raise ValueError("Tushare token must be supplied explicitly")
        self._token = token.strip()
        if client is None:
            try:
                import tushare as ts
            except ImportError as error:
                raise RuntimeError(
                    "Install the data extra with: pip install 'tensoralpha[data]'"
                ) from error
            client = ts.pro_api(self._token)
        self._client = client

    def fetch_daily(self, start_date: str, end_date: str) -> pd.DataFrame:
        start = pd.Timestamp(start_date).strftime("%Y%m%d")
        end = pd.Timestamp(end_date).strftime("%Y%m%d")
        frame = self._client.daily(start_date=start, end_date=end)
        if frame is None or frame.empty:
            raise RuntimeError(f"Tushare returned no daily rows for {start}..{end}")
        result = frame.rename(
            columns={
                "trade_date": "date",
                "ts_code": "symbol",
                "vol": "volume",
            }
        ).copy()
        result["date"] = pd.to_datetime(result["date"], format="%Y%m%d")
        result["volume"] = pd.to_numeric(result["volume"]) * 100.0
        result["amount"] = pd.to_numeric(result["amount"]) * 1000.0
        return validate_panel(result)

    def fetch_enrichment(
        self,
        endpoint: str,
        start_date: str,
        end_date: str,
        *,
        symbols: Iterable[str] | None = None,
        available_after: str | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Fetch a public Tushare enrichment table with an explicit PIT timestamp.

        Daily market-derived endpoints are available on `trade_date`. Financial
        and chip facts are fetched per symbol and carry separate report/event
        and announcement/availability dates. Financial start/end values bound
        report periods; `available_after` is the announcement watermark for an
        incremental local store. The caller owns provider permissions and may
        persist the result with a local store.
        """

        supported = {"daily_basic", "moneyflow", "fina_indicator", "cyq_perf"}
        if endpoint not in supported:
            raise ValueError(f"unsupported Tushare enrichment endpoint: {endpoint}")
        method = getattr(self._client, endpoint, None)
        if method is None:
            raise RuntimeError(f"configured Tushare client does not provide {endpoint}")
        start = pd.Timestamp(start_date).strftime("%Y%m%d")
        end = pd.Timestamp(end_date).strftime("%Y%m%d")
        requested_symbols = tuple(dict.fromkeys(str(symbol).strip() for symbol in symbols or ()))
        if endpoint in {"fina_indicator", "cyq_perf"} and not requested_symbols:
            raise ValueError(f"{endpoint} requires explicit symbols for complete PIT retrieval")
        frames: list[pd.DataFrame] = []
        if endpoint in {"daily_basic", "moneyflow"}:
            # Both endpoints cap all-market range responses. One session per
            # call has a bounded universe and cannot silently truncate rows.
            for session in pd.bdate_range(pd.Timestamp(start), pd.Timestamp(end)):
                response = method(trade_date=session.strftime("%Y%m%d"))
                if response is not None and not response.empty:
                    frames.append(response)
        elif endpoint == "fina_indicator":
            date_windows = _date_windows(pd.Timestamp(start), pd.Timestamp(end))
            for symbol in requested_symbols:
                for window_start, window_end in date_windows:
                    response = method(ts_code=symbol, start_date=window_start, end_date=window_end)
                    if response is not None and not response.empty:
                        frames.append(response)
        else:  # cyq_perf is a per-symbol, per-trading-session endpoint.
            for symbol in requested_symbols:
                for session in pd.bdate_range(pd.Timestamp(start), pd.Timestamp(end)):
                    response = method(ts_code=symbol, trade_date=session.strftime("%Y%m%d"))
                    if response is not None and not response.empty:
                        frames.append(response)
        if not frames:
            raise RuntimeError(f"Tushare returned no {endpoint} rows for {start}..{end}")
        frame = pd.concat(frames, ignore_index=True)
        result = frame.rename(columns={"ts_code": "symbol"}).copy()
        if "symbol" not in result.columns:
            raise RuntimeError(f"Tushare {endpoint} response does not include ts_code")
        event_column = "end_date" if endpoint == "fina_indicator" else "trade_date"
        if endpoint == "fina_indicator" and "ann_date" not in result.columns:
            raise RuntimeError("Tushare fina_indicator response has no ann_date")
        if event_column not in result.columns:
            event_column = "ann_date" if "ann_date" in result.columns else None
        if event_column is None:
            raise RuntimeError(f"Tushare {endpoint} response has no supported PIT date column")
        availability_column = "ann_date" if "ann_date" in result.columns else event_column
        result["event_date"] = pd.to_datetime(result[event_column], errors="coerce")
        result["available_at"] = pd.to_datetime(result[availability_column], errors="coerce")
        if available_after is not None:
            watermark = pd.Timestamp(available_after).normalize()
            result = result.loc[result["available_at"] > watermark].copy()
        # A revised financial report may be returned more than once for the
        # same public timestamp. Keep the latest reported period deterministically.
        if result.duplicated(["symbol", "available_at"]).any():
            sort_columns = ["symbol", "available_at"]
            if "end_date" in result.columns:
                result["_period_sort"] = pd.to_datetime(result["end_date"], errors="coerce")
                sort_columns.append("_period_sort")
            result = result.sort_values(sort_columns, kind="stable").drop_duplicates(
                ["symbol", "available_at"], keep="last"
            )
            result = result.drop(columns=["_period_sort"], errors="ignore")
        return validate_pit_frame(result)
