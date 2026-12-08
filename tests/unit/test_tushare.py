# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
import pandas as pd


class _FakeDailyClient:
    def daily(self, **kwargs):
        assert kwargs["start_date"] == "20240102"
        assert kwargs["end_date"] == "20240103"
        return pd.DataFrame(
            {
                "trade_date": ["20240103", "20240102"],
                "ts_code": ["000001.SZ", "000001.SZ"],
                "open": [10.1, 10.0],
                "high": [10.3, 10.2],
                "low": [9.9, 9.8],
                "close": [10.2, 10.1],
                "vol": [1000.0, 900.0],
                "amount": [10200.0, 9090.0],
            }
        )


def test_tushare_source_normalizes_provider_columns_without_network():
    from tensoralpha.data.tushare import TushareDailySource

    source = TushareDailySource(token="not-a-real-token", client=_FakeDailyClient())
    result = source.fetch_daily("2024-01-02", "2024-01-03")

    assert list(result["date"]) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
    assert result["symbol"].eq("000001.SZ").all()
    assert result["volume"].tolist() == [90000.0, 100000.0]


class _FakeEnrichmentClient:
    def daily_basic(self, **kwargs):
        if kwargs["trade_date"] == "20240103":
            return pd.DataFrame()
        assert kwargs["trade_date"] == "20240102"
        return pd.DataFrame(
            {
                "trade_date": ["20240102"],
                "ts_code": ["000001.SZ"],
                "turnover_rate": [3.2],
                "circ_mv": [1_000_000.0],
            }
        )


def test_tushare_enrichment_marks_trade_date_as_available_without_network():
    from tensoralpha.data.tushare import TushareDailySource

    source = TushareDailySource(token="not-a-real-token", client=_FakeEnrichmentClient())
    result = source.fetch_enrichment("daily_basic", "2024-01-02", "2024-01-03")

    assert result.loc[0, "symbol"] == "000001.SZ"
    assert result.loc[0, "event_date"] == pd.Timestamp("2024-01-02")
    assert result.loc[0, "available_at"] == pd.Timestamp("2024-01-02")


class _FakeFinancialClient:
    def fina_indicator(self, **kwargs):
        assert kwargs == {"ts_code": "000001.SZ", "start_date": "20240301", "end_date": "20240331"}
        return pd.DataFrame(
            {
                "ts_code": ["000001.SZ"],
                "end_date": ["20231231"],
                "ann_date": ["20240315"],
                "roe_dt": [10.2],
            }
        )


def test_tushare_financial_facts_keep_report_period_separate_from_announcement():
    from tensoralpha.data.tushare import TushareDailySource

    source = TushareDailySource(token="not-a-real-token", client=_FakeFinancialClient())
    result = source.fetch_enrichment(
        "fina_indicator", "2024-03-01", "2024-03-31", symbols=["000001.SZ"]
    )

    assert result.loc[0, "event_date"] == pd.Timestamp("2023-12-31")
    assert result.loc[0, "available_at"] == pd.Timestamp("2024-03-15")


def test_tushare_financial_facts_apply_announcement_watermark():
    from tensoralpha.data.tushare import TushareDailySource

    source = TushareDailySource(token="not-a-real-token", client=_FakeFinancialClient())
    result = source.fetch_enrichment(
        "fina_indicator",
        "2024-03-01",
        "2024-03-31",
        symbols=["000001.SZ"],
        available_after="2024-03-15",
    )

    assert result.empty


def test_tushare_enrichment_partitions_long_backfills_before_provider_calls():
    from tensoralpha.data.tushare import _date_windows

    assert _date_windows(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-03-15")) == [
        ("20240101", "20240131"),
        ("20240201", "20240302"),
        ("20240303", "20240315"),
    ]
