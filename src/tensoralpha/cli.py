# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Single command-line interface for the public TensorAlpha workflow."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from tensoralpha.backtest import BacktestConfig, BacktestEngine, BrokerConfig
from tensoralpha.data import ParquetPanelStore, TradableUniverse, asof_join, validate_panel
from tensoralpha.demo import generate_demo_panel
from tensoralpha.features import (
    PIT_ONLY_FACTOR_COLUMNS,
    FeaturePipeline,
    FeatureSpec,
    TargetSpec,
    add_forward_rank_target,
    default_feature_registry,
)
from tensoralpha.features.sessions import future_session_values
from tensoralpha.inference import ModelArtifact
from tensoralpha.models import TransformerConfig, create_ranker
from tensoralpha.paper import PaperTrader
from tensoralpha.settings import Settings
from tensoralpha.strategy import TopNRotationStrategy
from tensoralpha.training import (
    ModelTrainer,
    PanelSequenceDataset,
    PurgedWalkForwardSplit,
    TrainingConfig,
    liquidity_sample_weights,
    run_purged_oof,
)
from tensoralpha.visualization import render_backtest_svg


def _read_frame(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if source.suffix.lower() == ".parquet":
        return pd.read_parquet(source)
    if source.suffix.lower() == ".csv":
        frame = pd.read_csv(source)
        if "date" in frame.columns:
            frame["date"] = pd.to_datetime(frame["date"], errors="raise")
        return frame
    raise ValueError(f"unsupported tabular format: {source.suffix}")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tensoralpha",
        description="Transformer research, OOF, backtesting, and paper trading",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="run a complete synthetic backtest")
    demo.add_argument("--output", type=Path, default=Path("artifacts/demo"))
    demo.add_argument("--days", type=int, default=260)
    demo.add_argument("--assets", type=int, default=40)
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--top-n", type=int, default=10)

    train = subparsers.add_parser("train", help="train one Transformer model")
    train.add_argument("--market", type=Path, required=True)
    train.add_argument("--pit-facts", type=Path, default=None)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--sequence-length", type=int, default=60)
    train.add_argument("--horizon", type=int, default=1)
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--batch-size", type=int, default=512)
    train.add_argument("--device", default="cpu")
    train.add_argument("--seed", type=int, default=42)
    _add_research_arguments(train)

    oof = subparsers.add_parser("oof", help="train purged folds and write OOF scores")
    oof.add_argument("--market", type=Path, required=True)
    oof.add_argument("--pit-facts", type=Path, default=None)
    oof.add_argument("--output", type=Path, required=True)
    oof.add_argument("--sequence-length", type=int, default=60)
    oof.add_argument("--horizon", type=int, default=1)
    oof.add_argument("--folds", type=int, default=5)
    oof.add_argument("--purge-days", type=int, default=20)
    oof.add_argument("--min-train-days", type=int, default=756)
    oof.add_argument("--epochs", type=int, default=20)
    oof.add_argument("--batch-size", type=int, default=512)
    oof.add_argument("--device", default="cpu")
    oof.add_argument("--seed", type=int, default=42)
    _add_research_arguments(oof)

    backtest = subparsers.add_parser("backtest", help="run event-driven backtest")
    backtest.add_argument("--market", type=Path, required=True)
    backtest.add_argument("--signals", type=Path, required=True)
    backtest.add_argument("--output", type=Path, required=True)
    backtest.add_argument("--initial-cash", type=float, default=1_000_000.0)
    backtest.add_argument("--top-n", type=int, default=10)

    paper_create = subparsers.add_parser("paper-create", help="create an offline paper account")
    paper_create.add_argument("--account", type=Path, required=True)
    paper_create.add_argument("--initial-cash", type=float, default=1_000_000.0)
    paper_create.add_argument("--top-n", type=int, default=10)

    paper_tick = subparsers.add_parser("paper-tick", help="advance one paper-trading day")
    paper_tick.add_argument("--account", type=Path, required=True)
    paper_tick.add_argument("--market", type=Path, required=True)
    paper_tick.add_argument("--signals", type=Path, required=True)

    fetch = subparsers.add_parser("fetch-data", help="download Tushare daily data")
    fetch.add_argument("--start", required=True)
    fetch.add_argument("--end", required=True)
    fetch.add_argument("--output", type=Path, required=True)

    run_config = subparsers.add_parser("run-config", help="execute a checked-in JSON profile")
    run_config.add_argument("config", type=Path)
    return parser


def _add_research_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--feature-profile", choices=("compact", "a_share_factors"), default="compact"
    )
    parser.add_argument(
        "--target-profile", choices=("forward_rank", "causal_rank"), default="forward_rank"
    )
    parser.add_argument(
        "--horizons",
        default=None,
        help="comma-separated causal holding horizons; defaults to --horizon",
    )
    parser.add_argument(
        "--model",
        choices=("transformer", "lstm", "attention_lstm", "film_tower"),
        default="transformer",
    )
    parser.add_argument(
        "--tower-widths", default=None, help="comma-separated feature widths required by film_tower"
    )
    parser.add_argument(
        "--objective",
        choices=("mse", "rank_ic", "ndcg", "ic_ndcg", "topn_asymmetric"),
        default="mse",
    )
    parser.add_argument(
        "--neutralize",
        default=None,
        help="comma-separated PIT columns for causal target neutralization",
    )
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--early-stopping-patience", type=int, default=None)
    parser.add_argument("--dropout-end", type=float, default=None)
    parser.add_argument(
        "--universe-policy",
        choices=("a_share", "none"),
        default="a_share",
        help="apply the auditable A-share tradability policy before labels and sequences",
    )
    parser.add_argument(
        "--liquidity-weighting",
        action="store_true",
        help="weight same-date samples by their PIT amount during training",
    )
    parser.add_argument("--liquidity-high-weight", type=float, default=2.0)


def _prepare_training_panel(
    path: Path,
    horizon: int,
    feature_profile: str,
    target_profile: str,
    neutralize: str | None,
    horizons: str | None,
    pit_facts: Path | None,
    universe_policy: str,
):
    market = validate_panel(_read_frame(path))
    if feature_profile == "a_share_factors":
        prefilled = sorted(set(PIT_ONLY_FACTOR_COLUMNS).intersection(market.columns))
        if prefilled:
            raise ValueError(
                "a_share_factors PIT fields must not be prefilled in --market: "
                f"{prefilled}; provide them through --pit-facts"
            )
        if pit_facts is None:
            raise ValueError(
                "a_share_factors requires --pit-facts so non-market factors are PIT joined"
            )
    if pit_facts is not None:
        market = asof_join(market, _read_frame(pit_facts))
    universe_decisions = pd.DataFrame()
    if universe_policy == "a_share":
        universe_decisions = TradableUniverse().evaluate_panel(market)
        market = market.merge(
            universe_decisions,
            on=["date", "symbol"],
            how="left",
            validate="one_to_one",
        )
    else:
        market["eligible"] = True
    if feature_profile == "compact":
        pipeline = FeaturePipeline()
        featured = pipeline.transform(market)
        feature_names = list(pipeline.feature_names)
        feature_spec = FeatureSpec(
            "compact",
            tuple(feature_names),
            tuple((name, "none") for name in feature_names),
            "compact/v1",
        )
    else:
        featured, feature_spec = default_feature_registry().transform(feature_profile, market)
        feature_names = list(feature_spec.feature_names)
    selected_horizons = _parse_horizons(horizon, horizons)
    if target_profile == "forward_rank":
        if len(selected_horizons) != 1:
            raise ValueError(
                "forward_rank supports exactly one horizon; use causal_rank for multi-horizon labels"
            )
        selected_horizon = selected_horizons[0]
        training_panel = add_forward_rank_target(featured, horizon=selected_horizon)
        target_name = "target_rank"
        target_contract: dict[str, object] = {
            "profile": "forward_rank",
            "horizon": selected_horizon,
            "alignment": "close_t_to_close_t_plus_horizon",
            "purge_days": selected_horizon,
        }
    else:
        neutralize_columns = tuple(
            part.strip() for part in (neutralize or "").split(",") if part.strip()
        )
        target_spec = TargetSpec(horizons=selected_horizons, neutralize_columns=neutralize_columns)
        training_panel = target_spec.build(featured)
        target_name = target_spec.target_column
        target_contract = {"profile": "causal_rank", **target_spec.to_dict()}
    training_panel = _apply_execution_eligibility(
        training_panel,
        target_name=target_name,
        target_profile=target_profile,
        horizons=selected_horizons,
    )
    return (
        feature_names,
        feature_spec,
        training_panel,
        target_name,
        target_contract,
        universe_decisions,
    )


def _apply_execution_eligibility(
    panel: pd.DataFrame,
    *,
    target_name: str,
    target_profile: str,
    horizons: tuple[int, ...],
) -> pd.DataFrame:
    """Keep full sessions for features/sequences, but emit only executable signals."""

    result = panel.copy()
    eligible = result["eligible"].fillna(False).astype(bool)
    executable = eligible.copy()
    if target_profile == "causal_rank":
        executable &= future_session_values(result, eligible, 1).eq(True)
        for horizon in horizons:
            executable &= future_session_values(result, eligible, horizon + 1).eq(True)
        rank_source = "target_return"
    else:
        horizon = horizons[0]
        executable &= future_session_values(result, eligible, horizon).eq(True)
        rank_source = "forward_return"
    result["_training_eligible"] = executable
    valid_values = result[rank_source].where(executable)
    result[target_name] = valid_values.groupby(result["date"], sort=False).rank(
        pct=True, method="average"
    )
    return result


def _parse_horizons(default_horizon: int, raw_horizons: str | None) -> tuple[int, ...]:
    if raw_horizons is None:
        return (default_horizon,)
    try:
        values = tuple(int(part.strip()) for part in raw_horizons.split(",") if part.strip())
    except ValueError as error:
        raise ValueError("horizons must be comma-separated positive integers") from error
    if not values or any(value < 1 for value in values) or len(set(values)) != len(values):
        raise ValueError("horizons must be unique positive integers")
    return values


def _validate_purge_days(purge_days: int, target_contract: dict[str, object]) -> None:
    required = int(target_contract["purge_days"])
    if purge_days < required:
        raise ValueError(
            f"the selected target requires at least {required} purge days; received {purge_days}"
        )


def _small_public_model(input_dim: int) -> TransformerConfig:
    return TransformerConfig(
        input_dim=input_dim,
        d_model=128,
        nhead=8,
        num_layers=3,
        dim_feedforward=256,
        dropout=0.1,
    )


def _ranker_configuration(
    input_dim: int, model_name: str, tower_widths: str | None
) -> dict[str, object]:
    if model_name == "transformer":
        return _small_public_model(input_dim).to_dict()
    if model_name in {"lstm", "attention_lstm"}:
        return {"input_dim": input_dim, "hidden_dim": 128, "num_layers": 2, "dropout": 0.1}
    if tower_widths is None:
        raise ValueError("film_tower requires --tower-widths")
    try:
        widths = tuple(int(part.strip()) for part in tower_widths.split(",") if part.strip())
    except ValueError as error:
        raise ValueError("tower widths must be comma-separated positive integers") from error
    if len(widths) < 2 or any(width < 1 for width in widths) or sum(widths) != input_dim:
        raise ValueError(
            "tower widths must contain at least two positive values summing to input_dim"
        )
    return {"input_dim": input_dim, "hidden_dim": 128, "dropout": 0.1, "tower_widths": widths}


def _write_research_manifest(
    output: Path,
    *,
    feature_profile: str,
    feature_spec: FeatureSpec,
    target_profile: str,
    target_contract: dict[str, object],
    model_name: str,
    objective: str,
    sequence_length: int,
) -> None:
    _write_json(
        output / "research_manifest.json",
        {
            "feature_profile": feature_profile,
            "feature_names": list(feature_spec.feature_names),
            "feature_fingerprint": feature_spec.fingerprint,
            "target_profile": target_profile,
            "target": target_contract,
            "model": model_name,
            "objective": objective,
            "sequence_length": sequence_length,
        },
    )


def _run_demo(args) -> int:
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    demo = generate_demo_panel(args.days, args.assets, args.seed)
    result = BacktestEngine(BacktestConfig(initial_cash=1_000_000.0, top_n=args.top_n)).run(
        demo.market, demo.signals
    )
    demo.market.to_csv(output / "market.csv", index=False)
    demo.signals.to_csv(output / "signals.csv", index=False)
    result.nav.to_csv(output / "backtest_nav.csv", index=False)
    render_backtest_svg(result.nav, output / "backtest_nav.svg")
    result.trades.to_csv(output / "backtest_trades.csv", index=False)
    final_nav = float(result.nav.iloc[-1]["nav"])
    _write_json(
        output / "summary.json",
        {
            "synthetic": True,
            "days": args.days,
            "assets": args.assets,
            "seed": args.seed,
            "trades": len(result.trades),
            "final_nav": final_nav,
            "total_return": final_nav / 1_000_000.0 - 1.0,
        },
    )
    print(f"Synthetic demo written to {output}")
    return 0


def _run_train(args) -> int:
    feature_names, feature_spec, panel, target_name, target_contract, universe_decisions = (
        _prepare_training_panel(
            args.market,
            args.horizon,
            args.feature_profile,
            args.target_profile,
            args.neutralize,
            args.horizons,
            args.pit_facts,
            args.universe_policy,
        )
    )
    dataset = PanelSequenceDataset(
        panel,
        feature_names=feature_names,
        target_name=target_name,
        sequence_length=args.sequence_length,
        sample_mask_name="_training_eligible",
    )
    model_config = _ranker_configuration(len(feature_names), args.model, args.tower_widths)
    model = create_ranker(args.model, model_config)
    trainer = ModelTrainer(
        model,
        TrainingConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            device=args.device,
            seed=args.seed,
            objective=args.objective,
            group_by_date=args.objective != "mse",
            warmup_epochs=args.warmup_epochs,
            early_stopping_patience=args.early_stopping_patience,
            dropout_end=args.dropout_end,
            liquidity_weighting=args.liquidity_weighting,
            liquidity_high_weight=args.liquidity_high_weight,
        ),
    )
    weights = (
        liquidity_sample_weights(dataset, panel, high_weight=args.liquidity_high_weight)
        if args.liquidity_weighting
        else None
    )
    history = trainer.fit(dataset, sample_weights=weights)
    ModelArtifact.save(
        args.output,
        model,
        feature_names=feature_names,
        sequence_length=args.sequence_length,
    )
    _write_json(args.output / "training_history.json", {"epochs": [asdict(x) for x in history]})
    if not universe_decisions.empty:
        universe_decisions.to_parquet(args.output / "universe_decisions.parquet", index=False)
    _write_research_manifest(
        args.output,
        feature_profile=args.feature_profile,
        feature_spec=feature_spec,
        target_profile=args.target_profile,
        target_contract=target_contract,
        model_name=args.model,
        objective=args.objective,
        sequence_length=args.sequence_length,
    )
    return 0


def _run_oof(args) -> int:
    feature_names, feature_spec, panel, target_name, target_contract, universe_decisions = (
        _prepare_training_panel(
            args.market,
            args.horizon,
            args.feature_profile,
            args.target_profile,
            args.neutralize,
            args.horizons,
            args.pit_facts,
            args.universe_policy,
        )
    )
    output = args.output.expanduser().resolve()
    _validate_purge_days(args.purge_days, target_contract)
    model_config = _ranker_configuration(len(feature_names), args.model, args.tower_widths)
    result = run_purged_oof(
        panel,
        feature_names=feature_names,
        target_name=target_name,
        sequence_length=args.sequence_length,
        splitter=PurgedWalkForwardSplit(
            n_splits=args.folds,
            purge_days=args.purge_days,
            min_train_days=args.min_train_days,
        ),
        model_config=model_config,
        training_config=TrainingConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            device=args.device,
            seed=args.seed,
            objective=args.objective,
            group_by_date=args.objective != "mse",
            warmup_epochs=args.warmup_epochs,
            early_stopping_patience=args.early_stopping_patience,
            dropout_end=args.dropout_end,
            liquidity_weighting=args.liquidity_weighting,
            liquidity_high_weight=args.liquidity_high_weight,
        ),
        artifact_dir=output / "models",
        model_name=args.model,
        sample_mask_name="_training_eligible",
    )
    output.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output / "oof_predictions.parquet", index=False)
    if not universe_decisions.empty:
        universe_decisions.to_parquet(output / "universe_decisions.parquet", index=False)
    _write_research_manifest(
        output,
        feature_profile=args.feature_profile,
        feature_spec=feature_spec,
        target_profile=args.target_profile,
        target_contract=target_contract,
        model_name=args.model,
        objective=args.objective,
        sequence_length=args.sequence_length,
    )
    return 0


def _run_backtest(args) -> int:
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    result = BacktestEngine(BacktestConfig(initial_cash=args.initial_cash, top_n=args.top_n)).run(
        _read_frame(args.market), _read_frame(args.signals)
    )
    result.nav.to_csv(output / "nav.csv", index=False)
    result.trades.to_csv(output / "trades.csv", index=False)
    return 0


def _run_paper_create(args) -> int:
    PaperTrader.create(
        args.account,
        initial_cash=args.initial_cash,
        strategy=TopNRotationStrategy(top_n=args.top_n),
        broker_config=BrokerConfig(),
    )
    return 0


def _run_paper_tick(args) -> int:
    trader = PaperTrader.load(args.account)
    fills = trader.tick(_read_frame(args.market), _read_frame(args.signals))
    print(f"Executed {len(fills)} fills")
    return 0


def _run_fetch(args) -> int:
    from tensoralpha.data.tushare import TushareDailySource

    settings = Settings.from_env()
    source = TushareDailySource(settings.require_tushare_token())
    ParquetPanelStore(args.output).write(source.fetch_daily(args.start, args.end))
    return 0


def _run_config(args) -> int:
    payload = json.loads(args.config.read_text(encoding="utf-8"))
    command = payload.get("command")
    arguments = payload.get("arguments", {})
    if not isinstance(command, str) or command == "run-config":
        raise ValueError("config command must name a non-recursive CLI command")
    if not isinstance(arguments, dict):
        raise ValueError("config arguments must be a JSON object")
    forwarded = [command]
    for name, value in arguments.items():
        option = "--" + str(name).replace("_", "-")
        if isinstance(value, bool):
            if value:
                forwarded.append(option)
            continue
        if value is None:
            continue
        forwarded.extend([option, str(value)])
    return main(forwarded)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as error:
        if argv is not None:
            return int(error.code)
        raise
    handlers = {
        "demo": _run_demo,
        "train": _run_train,
        "oof": _run_oof,
        "backtest": _run_backtest,
        "paper-create": _run_paper_create,
        "paper-tick": _run_paper_tick,
        "fetch-data": _run_fetch,
        "run-config": _run_config,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
