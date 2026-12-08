# Point-in-Time Research Expansion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add release-safe PIT data contracts, configurable causal factors and targets, cross-sectional ranking training, and three public ranker architectures to TensorAlpha.

**Architecture:** Point-in-time data is provider-neutral and is joined before feature creation. Feature and target specs are ordered, fingerprinted objects. Training groups samples by date, while all rankers retain TensorAlpha's scalar-score sequence interface.

**Tech Stack:** Python 3.10+, pandas, NumPy, PyTorch, pytest, Ruff, optional Tushare.

## Global Constraints

- Preserve the existing compact `FeaturePipeline` and default Transformer CLI behavior.
- Accept only public provider calls; never commit market data, credentials, model weights, artifacts, local paths, or scheduler code.
- Normalize all date-like fields to session dates and enforce `available_at <= date` for every PIT join.
- Build tests before production implementations and run the named test command before every commit.
- Keep all new rankers compatible with an input tensor shaped `[batch, sequence, input_dim]` and output `[batch]`.

---

### Task 1: PIT data and tradable universe

**Files:**
- Create: `src/tensoralpha/data/pit.py`
- Modify: `src/tensoralpha/data/__init__.py`, `src/tensoralpha/data/tushare.py`
- Test: `tests/unit/test_pit.py`, `tests/unit/test_tushare.py`

**Interfaces:**
- Produces `validate_pit_frame(frame) -> pd.DataFrame`, `asof_join(market, facts) -> pd.DataFrame`, and `TradableUniverse.evaluate(market, as_of) -> pd.DataFrame`.
- Consumes canonical market fields and PIT facts with `symbol`, `available_at`, and optional eligibility columns.

- [ ] **Step 1: Write failing PIT tests**

```python
def test_asof_join_does_not_use_a_later_available_fact():
    joined = asof_join(market, facts)
    assert joined.loc[joined.date == pd.Timestamp("2024-01-02"), "book_to_price"].isna().all()
```

- [ ] **Step 2: Verify the tests fail because PIT APIs are unavailable**

Run: `python -m pytest tests/unit/test_pit.py -v`

- [ ] **Step 3: Implement validation, as-of merge, universe eligibility, and optional enrichment fetches**

```python
class TradableUniverse:
    def evaluate(self, market: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
        day = pd.Timestamp(as_of).normalize()
        rows = validate_panel(market).query("date == @day")
        return pd.DataFrame(
            {
                "date": rows["date"],
                "symbol": rows["symbol"],
                "eligible": ~rows["is_st"].fillna(False),
                "exclusion_reason": rows["is_st"].map({True: "st"}),
            }
        )
```

- [ ] **Step 4: Verify PIT and provider tests pass**

Run: `python -m pytest tests/unit/test_pit.py tests/unit/test_tushare.py -v`

### Task 2: Feature registry and causal targets

**Files:**
- Create: `src/tensoralpha/features/registry.py`, `src/tensoralpha/features/packs.py`, `src/tensoralpha/features/targets.py`
- Modify: `src/tensoralpha/features/__init__.py`
- Test: `tests/unit/test_feature_registry.py`, `tests/unit/test_targets.py`

**Interfaces:**
- Produces `FeatureSpec`, `FeatureRegistry`, `build_a_share_factor_pack`, and `TargetSpec.build(panel)`.
- Consumes a validated panel plus optional PIT-enriched columns.

- [ ] **Step 1: Write failing feature and target tests**

```python
def test_target_residualization_removes_daily_size_linear_component():
    target = TargetSpec(horizons=(1,), neutralize_columns=("ln_circ_mv",)).build(panel)
    assert abs(target.groupby("date").apply(daily_size_correlation).mean()) < 1e-8
```

- [ ] **Step 2: Verify the tests fail because registry and target APIs are unavailable**

Run: `python -m pytest tests/unit/test_feature_registry.py tests/unit/test_targets.py -v`

- [ ] **Step 3: Implement ordered feature specs, robust normalization, factor pack, and target construction**

```python
@dataclass(frozen=True, slots=True)
class TargetSpec:
    horizons: tuple[int, ...] = (1,)
    neutralize_columns: tuple[str, ...] = ()
```

- [ ] **Step 4: Verify feature regressions and new tests pass**

Run: `python -m pytest tests/unit/test_features.py tests/unit/test_feature_registry.py tests/unit/test_targets.py -v`

### Task 3: Date-aware ranking training

**Files:**
- Create: `src/tensoralpha/training/objectives.py`, `src/tensoralpha/training/sampler.py`
- Modify: `src/tensoralpha/training/trainer.py`, `src/tensoralpha/training/__init__.py`
- Test: `tests/unit/test_objectives.py`, `tests/unit/test_date_sampler.py`, `tests/unit/test_training.py`

**Interfaces:**
- Produces `RankingObjective`, `MSEObjective`, `RankICObjective`, `ApproxNDCGObjective`, `CompositeObjective`, and `DateGroupedBatchSampler`.
- Consumes model predictions, targets, and date-group sizes.

- [ ] **Step 1: Write failing grouping and gradient tests**

```python
def test_approx_ndcg_objective_returns_finite_gradient_for_two_daily_groups():
    loss = ApproxNDCGObjective()(scores, targets, group_sizes=[3, 3])
    loss.backward()
    assert torch.isfinite(scores.grad).all()
```

- [ ] **Step 2: Verify the tests fail because objective APIs are unavailable**

Run: `python -m pytest tests/unit/test_objectives.py tests/unit/test_date_sampler.py -v`

- [ ] **Step 3: Implement objectives, grouped sampler, warmup, early stopping, and liquidity weights**

```python
class DateGroupedBatchSampler(Sampler[list[int]]):
    def __iter__(self):
        yield from self._batches_by_target_date()
```

- [ ] **Step 4: Verify trainer tests pass**

Run: `python -m pytest tests/unit/test_objectives.py tests/unit/test_date_sampler.py tests/unit/test_training.py -v`

### Task 4: Selectable ranker families

**Files:**
- Create: `src/tensoralpha/models/lstm.py`, `src/tensoralpha/models/towers.py`, `src/tensoralpha/models/factory.py`
- Modify: `src/tensoralpha/models/__init__.py`, `src/tensoralpha/inference/artifact.py`
- Test: `tests/unit/test_ranker_families.py`, `tests/unit/test_model.py`, `tests/unit/test_training.py`

**Interfaces:**
- Produces `LSTMRanker`, `AttentionLSTMRanker`, `FiLMFeatureTowerRanker`, `FeatureTowerLayout`, and `create_ranker(name, config)`.
- Consumes the common sequence tensor and returns one score per sample.

- [ ] **Step 1: Write failing model factory and tensor-contract tests**

```python
def test_film_ranker_rejects_layout_that_does_not_partition_input_width():
    with pytest.raises(ValueError, match="input_dim"):
        FiLMFeatureTowerRanker(config, FeatureTowerLayout((2, 3)))
```

- [ ] **Step 2: Verify the tests fail because ranker APIs are unavailable**

Run: `python -m pytest tests/unit/test_ranker_families.py -v`

- [ ] **Step 3: Implement rankers and artifact model metadata**

```python
def create_ranker(name: str, config: dict[str, object]) -> nn.Module:
    return _RANKERS[name](config)
```

- [ ] **Step 4: Verify model and artifact tests pass**

Run: `python -m pytest tests/unit/test_ranker_families.py tests/unit/test_model.py tests/unit/test_training.py -v`

### Task 5: Reproducible workflow integration

**Files:**
- Create: `configs/research/pit_film.json`, `tests/integration/test_research_profile.py`
- Modify: `src/tensoralpha/cli.py`, `src/tensoralpha/training/workflow.py`, `README.md`, `docs/data.md`, `docs/training-oof.md`, `docs/modules.md`
- Test: `tests/integration/test_research_profile.py`, `tests/integration/test_cli.py`

**Interfaces:**
- Consumes JSON selection of feature, target, objective, model, and trainer profiles.
- Produces strict model metadata and a `research_manifest.json` with ordered feature names and fingerprints.

- [ ] **Step 1: Write a failing synthetic profile test**

```python
def test_research_profile_records_feature_target_and_model_contract(tmp_path):
    assert main(["run-config", str(profile)]) == 0
    assert json.loads((output / "research_manifest.json").read_text())["model"] == "film_tower"
```

- [ ] **Step 2: Verify it fails before profile support is implemented**

Run: `python -m pytest tests/integration/test_research_profile.py -v`

- [ ] **Step 3: Implement profile parsing, manifest output, and documentation**

```python
manifest = {"feature_spec": spec.fingerprint, "target": target_spec.to_dict(), "model": model_name}
```

- [ ] **Step 4: Run release verification**

Run: `python -m pytest -q && python -m ruff check src tests && python scripts/check_release.py`

## Commit sequence

1. `docs: specify point-in-time research expansion`
2. `feat(data): add point-in-time contracts and tradable universe`
3. `feat(features): add factor registry and causal targets`
4. `feat(training): add grouped ranking training and rankers`
5. `feat(workflow): add reproducible research profiles`
