# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
import json

import pandas as pd
import pytest


def _market(days: int = 12) -> pd.DataFrame:
    rows = []
    for symbol_index, symbol in enumerate(["A", "B", "C", "D"]):
        for day_index, date in enumerate(pd.bdate_range("2024-01-02", periods=days)):
            close = 10.0 + symbol_index + day_index * (0.03 + symbol_index * 0.005)
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "open": close * 0.99,
                    "high": close * 1.01,
                    "low": close * 0.98,
                    "close": close,
                    "volume": 100_000.0,
                    "amount": close * 100_000.0,
                    "turnover_rate": 1.0 + symbol_index,
                    "net_mf_amount": float(symbol_index),
                    "circ_mv": 1_000_000.0 * (symbol_index + 1),
                    "winner_rate": 0.1 * (symbol_index + 1),
                }
            )
    return pd.DataFrame(rows)


def test_research_profile_records_feature_target_and_model_contract(tmp_path):
    from tensoralpha.cli import main

    market = tmp_path / "market.csv"
    facts = tmp_path / "facts.csv"
    output = tmp_path / "model"
    profile = tmp_path / "profile.json"
    enriched = _market()
    factor_columns = ["turnover_rate", "net_mf_amount", "circ_mv", "winner_rate"]
    enriched.drop(columns=factor_columns).to_csv(market, index=False)
    enriched.loc[:, ["date", "symbol", *factor_columns]].assign(
        event_date=enriched["date"], available_at=enriched["date"]
    ).drop(columns=["date"]).to_csv(facts, index=False)
    profile.write_text(
        json.dumps(
            {
                "command": "train",
                "arguments": {
                    "market": str(market),
                    "pit_facts": str(facts),
                    "output": str(output),
                    "feature_profile": "a_share_factors",
                    "target_profile": "causal_rank",
                    "horizons": "1,2",
                    "model": "film_tower",
                    "tower_widths": "5,5",
                    "objective": "rank_ic",
                    "sequence_length": 4,
                    "epochs": 1,
                    "device": "cpu",
                },
            }
        ),
        encoding="utf-8",
    )

    assert main(["run-config", str(profile)]) == 0

    manifest = json.loads((output / "research_manifest.json").read_text(encoding="utf-8"))
    assert manifest["feature_profile"] == "a_share_factors"
    assert manifest["target_profile"] == "causal_rank"
    assert manifest["target"]["horizons"] == [1, 2]
    assert manifest["model"] == "film_tower"
    assert len(manifest["feature_fingerprint"]) == 64


def test_research_preparation_does_not_use_future_announced_facts(tmp_path):
    from tensoralpha.cli import _prepare_training_panel

    market = tmp_path / "market.csv"
    facts = tmp_path / "facts.csv"
    base = _market(days=8).drop(
        columns=["turnover_rate", "net_mf_amount", "circ_mv", "winner_rate"]
    )
    base.to_csv(market, index=False)
    facts_frame = pd.DataFrame(
        {
            "symbol": ["A", "B", "C", "D"],
            "event_date": ["2023-12-31"] * 4,
            "available_at": ["2024-01-08"] * 4,
            "roe_dt": [5.0, 6.0, 7.0, 8.0],
        }
    )
    facts_frame.to_csv(facts, index=False)

    _, _, panel, _, _, _ = _prepare_training_panel(
        market,
        1,
        "a_share_factors",
        "causal_rank",
        None,
        "1",
        facts,
        "a_share",
    )

    assert panel.loc[panel["date"] < pd.Timestamp("2024-01-08"), "roe_dt"].isna().all()
    assert panel.loc[panel["date"] >= pd.Timestamp("2024-01-08"), "roe_dt"].notna().all()


def test_research_preparation_rejects_prefilled_pit_factor_columns(tmp_path):
    from tensoralpha.cli import _prepare_training_panel

    market = tmp_path / "market.csv"
    facts = tmp_path / "facts.csv"
    _market(days=8).assign(roe_dt=42.0).to_csv(market, index=False)
    pd.DataFrame(
        {
            "symbol": ["A"],
            "event_date": ["2023-12-31"],
            "available_at": ["2024-01-08"],
            "unrelated_fact": [1.0],
        }
    ).to_csv(facts, index=False)

    with pytest.raises(ValueError, match="must not be prefilled"):
        _prepare_training_panel(
            market,
            1,
            "a_share_factors",
            "causal_rank",
            None,
            "1",
            facts,
            "a_share",
        )


def test_research_preparation_excludes_signal_when_next_session_is_not_tradable(tmp_path):
    from tensoralpha.cli import _prepare_training_panel

    market = tmp_path / "market.csv"
    panel = _market(days=8)
    panel.loc[(panel["symbol"] == "A") & (panel["date"] == pd.Timestamp("2024-01-04")), "is_st"] = (
        True
    )
    panel.to_csv(market, index=False)

    _, _, prepared, _, _, _ = _prepare_training_panel(
        market, 1, "compact", "causal_rank", None, "1", None, "a_share"
    )

    signal = prepared[
        (prepared["symbol"] == "A") & (prepared["date"] == pd.Timestamp("2024-01-03"))
    ].iloc[0]
    assert not bool(signal["_training_eligible"])
    assert pd.isna(signal["target_rank"])


def test_research_preparation_does_not_skip_a_missing_next_global_session(tmp_path):
    from tensoralpha.cli import _prepare_training_panel

    market = tmp_path / "market.csv"
    panel = _market(days=8)
    missing_date = pd.Timestamp("2024-01-03")
    panel = panel.loc[~((panel["symbol"] == "A") & (panel["date"] == missing_date))]
    panel.to_csv(market, index=False)

    _, _, prepared, _, _, _ = _prepare_training_panel(
        market, 1, "compact", "causal_rank", None, "1", None, "a_share"
    )

    first_signal = prepared[
        (prepared["symbol"] == "A") & (prepared["date"] == pd.Timestamp("2024-01-02"))
    ].iloc[0]
    assert not bool(first_signal["_training_eligible"])
    assert pd.isna(first_signal["target_rank"])


def test_oof_requires_a_purge_at_least_as_large_as_the_target_contract():
    from tensoralpha.cli import _validate_purge_days

    with pytest.raises(ValueError, match="requires at least 3"):
        _validate_purge_days(2, {"purge_days": 3})
