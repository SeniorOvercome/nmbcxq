# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd


def _enriched_panel(days: int = 30) -> pd.DataFrame:
    rows = []
    for symbol_index, symbol in enumerate(["000001.SZ", "000002.SZ"]):
        for day_index, date in enumerate(pd.bdate_range("2024-01-02", periods=days)):
            close = 10.0 + symbol_index * 3.0 + day_index * 0.1
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "open": close * 0.99,
                    "high": close * 1.02,
                    "low": close * 0.98,
                    "close": close,
                    "volume": 1_000_000.0 + day_index,
                    "amount": close * (1_000_000.0 + day_index),
                    "turnover_rate": 1.0 + symbol_index + day_index / 100,
                    "net_mf_amount": 100.0 * (symbol_index + 1),
                    "circ_mv": 1_000_000_000.0 * (symbol_index + 1),
                    "winner_rate": 0.2 + 0.1 * symbol_index,
                    "roe_dt": 5.0 + symbol_index,
                    "netprofit_yoy": 10.0 + symbol_index,
                    "event_surprise": float(symbol_index - 0.5),
                }
            )
    return pd.DataFrame(rows)


def test_feature_registry_has_stable_ordered_fingerprint_and_finite_factor_pack():
    from tensoralpha.features import default_feature_registry

    registry = default_feature_registry()
    result, spec = registry.transform("a_share_factors", _enriched_panel())

    assert spec.name == "a_share_factors"
    assert spec.feature_names == (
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
    assert len(spec.fingerprint) == 64
    assert np.isfinite(result.loc[:, spec.feature_names].to_numpy()).all()


def test_feature_registry_rejects_duplicate_pack_names():
    from tensoralpha.features import FeatureRegistry

    registry = FeatureRegistry()
    registry.register(
        "simple",
        ("feature",),
        {"feature": "none"},
        lambda frame: frame,
        formula_version="simple/v1",
    )

    try:
        registry.register(
            "simple",
            ("feature",),
            {"feature": "none"},
            lambda frame: frame,
            formula_version="simple/v1",
        )
    except ValueError as error:
        assert "already" in str(error)
    else:
        raise AssertionError("duplicate feature pack was accepted")


def test_feature_fingerprint_changes_when_formula_version_changes():
    from tensoralpha.features import FeatureRegistry

    def builder(frame):
        return frame.assign(feature=1.0)

    first = FeatureRegistry()
    second = FeatureRegistry()
    first_spec = first.register(
        "simple", ("feature",), {"feature": "none"}, builder, formula_version="simple/v1"
    )
    second_spec = second.register(
        "simple", ("feature",), {"feature": "none"}, builder, formula_version="simple/v2"
    )

    assert first_spec.fingerprint != second_spec.fingerprint


def test_factor_pack_treats_sustained_price_gains_as_positive_rsi():
    from tensoralpha.features.packs import build_a_share_factor_pack

    panel = _enriched_panel()
    result = build_a_share_factor_pack(panel)

    assert result.loc[result["symbol"] == "000001.SZ", "rsi_14"].iloc[-1] == 1.0
