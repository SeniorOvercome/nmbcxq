# Point-in-time research profiles

TensorAlpha's compact profile remains the default. The optional research profile makes every source, feature, target, model, and objective choice explicit in a checked-in JSON configuration.

## PIT data

`validate_pit_frame()` requires `symbol` and `available_at`; an optional `event_date` records when the fact occurred. The `a_share_factors` profile requires a separate `--pit-facts` CSV/Parquet source and rejects any PIT-only factor field prefilled in `--market`. The CLI joins facts only when `available_at <= market.date`, preserves the selected fact timestamp as `pit_available_at`, evaluates the default A-share tradable-universe policy once for the full panel, and writes `universe_decisions.parquet` beside every research artifact. Use `--universe-policy none` only for an explicitly documented exception.

Tushare enrichments are optional. `TushareDailySource.fetch_enrichment()` supports `daily_basic`, `moneyflow`, `fina_indicator`, and `cyq_perf`, but this repository neither distributes their results nor bypasses provider permissions.

## Feature and target profiles

`a_share_factors` is an opt-in feature pack with technical, liquidity, money-flow, size, chip, fundamental, and event-surprise fields. Missing optional PIT fields are neutral zero only after the PIT join. Its ordered names, normalization modes, and formula version are represented by `FeatureSpec.fingerprint`; bump the formula version whenever a builder changes and retain that fingerprint with every experiment.

`causal_rank` enters at the next session close and exits after the requested holding horizon. For example, `--horizons 1,2` averages the T+1 to T+2 and T+1 to T+3 holding returns before ranking them within the date. Features and labels are constructed on the complete session panel; only signals whose signal, entry, and exit sessions are tradable become training samples, so a suspension never compresses a rolling sequence or changes the holding clock. `--neutralize ln_circ_mv,ln_adv10` residualizes those cross-sectional exposures when both fields are available.

## Ranker and objective profiles

The public rankers are `transformer`, `lstm`, `attention_lstm`, and `film_tower`. The FiLM model requires explicit `--tower-widths`; the widths must sum to the ordered feature count. Objectives are `mse`, `rank_ic`, `ndcg`, `ic_ndcg`, and `topn_asymmetric`. Ranking objectives use date-grouped batches; `--liquidity-weighting` applies same-date amount weights without breaking those cross-sections. OOF rejects a purge shorter than the selected causal target's recorded `purge_days`.

```bash
tensoralpha run-config configs/research/pit_film.json
```

The command writes `research_manifest.json` with the feature fingerprint, target contract, ranker name, objective, and sequence length beside the artifact. Treat that manifest and the source-data snapshot as the minimum reproducibility record.


---

📡 Signals: [free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
