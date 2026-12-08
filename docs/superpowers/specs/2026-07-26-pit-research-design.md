# Point-in-Time Research Expansion Design

## Purpose

Extend TensorAlpha from a minimal OHLCV Transformer example into a reproducible, point-in-time equity-research toolkit without importing private datasets, machine-learning artifacts, credentials, or local operational automation.

## Scope

The implementation adds three independent layers.

1. `tensoralpha.data` receives point-in-time records and turns them into an auditable tradable universe.
2. `tensoralpha.features` receives a registry of past-only factor transforms and causal cross-sectional targets.
3. `tensoralpha.training` and `tensoralpha.models` receive date-aware ranking objectives and selectable ranker architectures.

The existing `FeaturePipeline`, `add_forward_rank_target`, Transformer artifact format, CLI defaults, demo, backtest, and paper account remain supported.

## Architecture

`PointInTimeFrame` uses `symbol`, `event_date`, and `available_at` as its temporal contract. `asof_join` only attaches a row whose availability time is no later than the requested market date. `TradableUniverse` reports both eligibility and the explicit exclusion reason, rather than silently dropping securities.

`FeatureRegistry` contains named feature builders and produces a `FeatureSpec` with ordered output names and a stable SHA-256 fingerprint. Factor packs are opt-in; the present 12-column `FeaturePipeline` remains the default compact profile. `TargetSpec` defines the holding horizon, rank target, and optional Size/Liquidity residualization.

Training keeps models independent of data providers. A `DateGroupedBatchSampler` preserves daily cross-sections, and objectives operate on one or more date groups. New rankers use the same `[batch, sequence, feature] -> [batch]` contract as `TransformerRanker`.

## Data flow

```text
provider rows -> PointInTimeFrame -> asof_join -> TradableUniverse
             -> FeatureRegistry -> TargetSpec -> PanelSequenceDataset
             -> DateGroupedBatchSampler + RankingObjective -> Ranker
             -> ModelArtifact metadata + CLI profile
```

## Public-release constraints

- Never distribute vendor data, trained weights, real account state, credentials, absolute paths, or internal report output.
- Tushare enrichment calls remain optional and require an explicit token.
- Synthetic fixtures cover every new public behavior.
- All point-in-time operations compare normalized dates and reject duplicate `(symbol, available_at)` versions.
- New model choices use PyTorch only; this release does not add TabM, TCN, decision-focused optimization, scheduling, email, or broker integrations.

## Initial model selection

The public model family is deliberately limited to the existing Transformer plus `LSTMRanker`, `AttentionLSTMRanker`, and `FiLMFeatureTowerRanker`. The FiLM model receives an explicit `FeatureTowerLayout`; it does not infer a semantic partition from column names.

## Verification strategy

Every implementation increment follows a red-green cycle. Unit tests prove future rows cannot alter past PIT joins, universe decisions, feature values, or target values. Integration tests train each ranker on a synthetic grouped panel, ensure objectives return finite gradients, and verify a configuration profile can select the feature, objective, and model combination reproducibly.


---

📡 free trading signals — daily picks → [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
