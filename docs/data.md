# Data contract

## Canonical panel

Market data is a long-form DataFrame with one row per `(date, symbol)`:

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `date` | datetime | trading day | normalized session date |
| `symbol` | string | — | provider security identifier |
| `open/high/low/close` | float | CNY | positive unadjusted or consistently adjusted prices |
| `volume` | float | shares | traded shares |
| `amount` | float | CNY | traded notional |

Optional execution flags are `suspended`, `limit_up`, and `limit_down`. Extra point-in-time columns are preserved.

`validate_panel()` rejects missing fields, duplicate keys, non-positive prices, negative volume/amount, and inconsistent high/low values. It returns data sorted by `(date, symbol)`.

## Point-in-time facts and universe

`validate_pit_frame()` accepts provider facts with `symbol`, `available_at`, and an optional `event_date`. It rejects duplicate `(symbol, available_at)` versions. `asof_join(market, facts)` attaches only rows public on or before each market date, preserving the matched timestamp as `pit_available_at`; event time alone is never treated as availability time.

`TradableUniverse.evaluate(market, as_of)` returns an auditable decision for all known securities, including a `no_market_row` reason when a previously listed security is absent that session. The default rules exclude ST, not-yet-listed, delisted, suspended, and zero-volume rows. Provider-specific values such as listing state, ST state, fundamentals, money flow, and chip fields are optional columns, not part of the canonical OHLCV requirement.

## Local storage

`ParquetPanelStore` writes through a temporary file and atomic replacement. Generated data belongs in `data/`, which is ignored by Git.

## Tushare

Install the optional provider and set `TENSORALPHA_TUSHARE_TOKEN` in the process environment. The adapter converts Tushare lots to shares and thousands of CNY to CNY.

This repository does not redistribute Tushare data. Users are responsible for provider authorization, rate limits, field availability, and redistribution terms.

`fetch_enrichment()` is available for `daily_basic`, `moneyflow`, `fina_indicator`, and `cyq_perf`. All-market daily endpoints are fetched one session at a time to stay below provider row caps. Financial and chip endpoints require explicit symbols; financial start/end dates bound report periods, facts retain `end_date` as `event_date` and `ann_date` as `available_at`, and `available_after` provides an announcement watermark for incremental stores. The caller must retain the source snapshot and verify provider completeness for its licensed universe.

## Synthetic data

`tensoralpha.demo.generate_demo_panel()` uses a fixed pseudo-random process. Its `DEMO` identifiers, prices, volumes, signals, and returns are synthetic and are safe for tests, examples, and CI.


---

[📡 free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
