# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
import pandas as pd
import pytest


def _market() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": [
                pd.Timestamp("2024-01-02"),
                pd.Timestamp("2024-01-03"),
                pd.Timestamp("2024-01-02"),
                pd.Timestamp("2024-01-03"),
            ],
            "symbol": ["000001.SZ", "000001.SZ", "000002.SZ", "000002.SZ"],
            "open": [10.0, 10.1, 20.0, 20.1],
            "high": [10.2, 10.3, 20.2, 20.3],
            "low": [9.8, 9.9, 19.8, 19.9],
            "close": [10.1, 10.2, 20.1, 20.2],
            "volume": [1_000.0, 1_000.0, 1_000.0, 0.0],
            "amount": [10_000.0, 10_100.0, 20_000.0, 0.0],
            "listing_date": ["20230101", "20230101", "20240103", "20240103"],
            "is_st": [False, False, True, True],
        }
    )


def test_asof_join_does_not_use_a_later_available_fact():
    from tensoralpha.data.pit import asof_join

    facts = pd.DataFrame(
        {
            "symbol": ["000001.SZ", "000001.SZ"],
            "event_date": ["20231231", "20240103"],
            "available_at": ["20240103", "20240104"],
            "book_to_price": [1.2, 1.5],
        }
    )

    joined = asof_join(_market(), facts)

    first_day = joined[
        (joined["date"] == pd.Timestamp("2024-01-02")) & (joined["symbol"] == "000001.SZ")
    ]
    second_day = joined[
        (joined["date"] == pd.Timestamp("2024-01-03")) & (joined["symbol"] == "000001.SZ")
    ]
    assert first_day["book_to_price"].isna().all()
    assert second_day["book_to_price"].tolist() == [1.2]
    assert second_day["pit_available_at"].tolist() == [pd.Timestamp("2024-01-03")]


def test_tradable_universe_reports_deterministic_exclusion_reasons():
    from tensoralpha.data.pit import TradableUniverse

    universe = TradableUniverse().evaluate(_market(), "2024-01-03")

    by_symbol = universe.set_index("symbol")
    assert bool(by_symbol.loc["000001.SZ", "eligible"])
    assert by_symbol.loc["000001.SZ", "exclusion_reason"] is None
    assert not bool(by_symbol.loc["000002.SZ", "eligible"])
    assert by_symbol.loc["000002.SZ", "exclusion_reason"] == "st"


def test_pit_frame_rejects_duplicate_available_versions():
    from tensoralpha.data.pit import DataValidationError, validate_pit_frame

    facts = pd.DataFrame(
        {
            "symbol": ["000001.SZ", "000001.SZ"],
            "available_at": ["2024-01-02", "2024-01-02"],
            "value": [1.0, 2.0],
        }
    )

    with pytest.raises(DataValidationError, match="duplicate"):
        validate_pit_frame(facts)


def test_tradable_universe_audits_absent_previously_listed_symbols():
    from tensoralpha.data.pit import TradableUniverse

    market = _market()
    market = market.loc[
        ~((market["symbol"] == "000001.SZ") & (market["date"] == pd.Timestamp("2024-01-03")))
    ]
    universe = TradableUniverse().evaluate(market, "2024-01-03").set_index("symbol")

    assert not bool(universe.loc["000001.SZ", "eligible"])
    assert universe.loc["000001.SZ", "exclusion_reason"] == "no_market_row"
