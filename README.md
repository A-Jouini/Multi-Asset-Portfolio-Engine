# Multi-Asset Portfolio Engine v1

A modular, cost-aware portfolio construction and backtesting engine with an interactive decision dashboard.

This project implements institutional-style capital allocation across multiple asset classes with strict no-lookahead rules, realistic transaction cost modeling, and reproducible backtests.

---

## Overview

The engine answers a practical portfolio question:

> How should capital be allocated across assets over time under realistic constraints and trading costs?

Supported allocation methods:

- `equal_weight`
- `min_variance`
- `risk_parity`

All methods are evaluated under identical:

- Monthly rebalancing  
- Long-only constraints  
- Maximum weight caps  
- Transaction cost modeling  
- Strict no-lookahead timing  

An interactive Streamlit dashboard provides comparative analytics and decision support.

---

## Features

### Portfolio Engine
- Multi-asset allocation across configurable tickers
- Rolling covariance estimation
- Long-only constraint enforcement with cap-aware redistribution
- Monthly walk-forward backtesting
- Turnover and transaction cost tracking
- Snapshot mode for deterministic offline runs
- Full offline test suite with no-lookahead validation

### Decision Dashboard
- KPI comparison (CAGR, Sharpe, Max Drawdown, Turnover, Costs)
- Interactive equity and drawdown charts
- Rolling Sharpe and rolling volatility
- Monthly return heatmaps
- Allocation weight evolution
- Turnover and cost breakdown
- Objective-based winner summary
- Exportable static HTML report

---

## Quick Start

Tested with Python `3.12+`.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -U pip
python -m pip install -e .[dev]
python -m portfolio_engine.run --config configs/base.yaml
```

---

## Run Tests

All tests are deterministic and run fully offline.

```bash
python -m pytest -q
```

---

## Two Run Modes

### 1) Live Mode (yfinance)

Downloads data from Yahoo Finance, applies cleaning rules, and runs the engine.

```bash
python -m portfolio_engine.run --config configs/base.yaml
```

---

### 2) Snapshot Mode (Deterministic / Offline)

Uses a pre-generated clean price snapshot and never calls yfinance.

Generate a snapshot:

```bash
python -m portfolio_engine.snapshot --config configs/base.yaml
```

Update config:

```yaml
data:
  source: "snapshot"
  snapshot_path: "data/snapshots/clean_prices_YYYYMMDD.csv"
```

Run:

```bash
python -m portfolio_engine.run --config configs/base.yaml
```

This ensures fully reproducible results.

---

## Launch Dashboard

Install dashboard dependencies:

```bash
python -m pip install -e .[dashboard]
```

Launch:

```bash
python -m portfolio_engine.dashboard.run_dashboard
```

The dashboard reads existing artifacts in `reports/` and does not re-run backtests.

---

## What the Engine Does

1. Loads and validates YAML configuration.
2. Downloads or loads price data.
3. Applies controlled forward-fill cleaning.
4. Computes rolling risk metrics.
5. Executes monthly walk-forward backtests.
6. Applies transaction costs before rebalance-day return.
7. Writes structured reports and artifacts.
8. Feeds outputs into an interactive decision dashboard.

---

## Locked v1 Behaviors

- Long-only portfolios (`allow_short=false`)
- Monthly rebalance frequency
- Constant weights between rebalances
- Warmup gate: `min_history_days >= lookback_window`
- Month-end mapping never uses future dates
- Strict no-lookahead (decisions use data through prior trading day)
- Transaction costs deducted before rebalance-day return
- Portfolio compounding uses simple returns
- Allocation methods limited to v1 scope only

---

## Key Configuration Rules

- `data.max_ffill_days` default `5`
- `allocations.cov_jitter_eps` default `1e-8`
- Feasibility constraint: `len(tickers) * max_weight >= 1`
- Warmup rule: `min_history_days >= lookback_window`

These constraints prevent unrealistic allocations and unstable optimizations.

---

## Outputs

Engine artifacts written to `reports/`:

- `metrics.csv`
- `equity_curves.csv`
- `weights.parquet` (or `weights.csv`)
- `daily_turnover.csv`
- `daily_costs.csv`
- `equity_curves.png`
- `drawdowns.png`
- `report.md`

Cache artifacts:

- `reports/cache/raw_prices.csv`
- `reports/cache/clean_prices.csv`
- `reports/cache/metadata.json`

Dashboard export:

- `reports/dashboard.html`

---

## Design Principles

- No lookahead bias
- Explicit transaction cost modeling
- Deterministic offline testing
- Modular architecture
- Separation of engine and visualization layers
- Reproducibility via snapshot mode

---

## Dependency Guidance

Install core + dev:

```bash
python -m pip install -e .[dev]
```

Install dashboard:

```bash
python -m pip install -e .[dashboard]
```

For stricter reproducibility, consider pinning transitive dependencies using tools such as `pip-tools` or `uv`.

---

## Screenshots

Add example screenshots under:

```
docs/images/dashboard_overview.png
docs/images/equity_drawdown.png
```

These significantly improve presentation when sharing the repository.

---

## Project Status

Version: v1 (Locked Scope)

This version intentionally limits complexity to:

- Equal Weight
- Minimum Variance
- Risk Parity

Future versions may introduce additional allocation methods or advanced features.