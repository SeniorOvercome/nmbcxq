# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd


def _target_panel() -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=3)
    rows = []
    for index, symbol in enumerate(["A", "B", "C", "D"], start=1):
        size = float(index)
        closes = [100.0, 100.0, 100.0 * (1.0 + size / 100)]
        for date, close in zip(dates, closes, strict=True):
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "open": close,
                    "high": close,
                    "low": close,
                    "close": close,
                    "volume": 1_000.0,
                    "amount": close * 1_000.0,
                    "ln_circ_mv": size,
                }
            )
    return pd.DataFrame(rows)


def test_target_spec_aligns_one_day_holding_after_next_session_entry():
    from tensoralpha.features import TargetSpec

    result = TargetSpec(horizons=(1,)).build(_target_panel())

    first = result[(result["date"] == pd.Timestamp("2024-01-02")) & (result["symbol"] == "D")].iloc[
        0
    ]
    assert np.isclose(first["forward_return_h1"], 0.04)
    assert first["target_rank"] == 1.0
    assert TargetSpec(horizons=(1,)).purge_days == 2


def test_target_residualization_removes_daily_size_linear_component():
    from tensoralpha.features import TargetSpec

    result = TargetSpec(horizons=(1,), neutralize_columns=("ln_circ_mv",)).build(_target_panel())
    first_day = result[result["date"] == pd.Timestamp("2024-01-02")]

    assert np.allclose(first_day["target_return"].to_numpy(), 0.0, atol=1e-12)


def test_target_spec_averages_multiple_execution_aligned_horizons():
    from tensoralpha.features import TargetSpec

    result = TargetSpec(horizons=(1, 2)).build(_target_panel())

    assert "forward_return_h2" in result
    assert TargetSpec(horizons=(1, 2)).purge_days == 3


def test_target_neutralization_marks_missing_exposures_ineligible_for_rank():
    from tensoralpha.features import TargetSpec

    panel = _target_panel()
    panel.loc[
        (panel["symbol"] == "D") & (panel["date"] == pd.Timestamp("2024-01-02")), "ln_circ_mv"
    ] = np.nan
    result = TargetSpec(horizons=(1,), neutralize_columns=("ln_circ_mv",)).build(panel)
    first_day = result[result["date"] == pd.Timestamp("2024-01-02")]

    assert first_day.loc[first_day["symbol"] == "D", "target_return"].isna().all()
    assert first_day.loc[first_day["symbol"] == "D", "target_rank"].isna().all()


def test_target_neutralization_rejects_cross_sections_without_residual_degrees_of_freedom():
    from tensoralpha.features import TargetSpec

    panel = _target_panel()[lambda frame: frame["symbol"].isin(["A", "B"])]
    result = TargetSpec(horizons=(1,), neutralize_columns=("ln_circ_mv",)).build(panel)

    assert result.loc[result["date"] == pd.Timestamp("2024-01-02"), "target_return"].isna().all()


def test_target_spec_does_not_skip_a_missing_global_trading_session():
    from tensoralpha.features import TargetSpec

    dates = pd.bdate_range("2024-01-02", periods=4)
    rows = []
    for symbol in ["A", "B"]:
        for index, date in enumerate(dates):
            if symbol == "A" and date == dates[1]:
                continue
            close = 10.0 + index
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "open": close,
                    "high": close,
                    "low": close,
                    "close": close,
                    "volume": 1_000.0,
                    "amount": close * 1_000.0,
                }
            )

    result = TargetSpec(horizons=(1,)).build(pd.DataFrame(rows))
    first_a = result[(result["symbol"] == "A") & (result["date"] == dates[0])].iloc[0]

    assert pd.isna(first_a["forward_return_h1"])
