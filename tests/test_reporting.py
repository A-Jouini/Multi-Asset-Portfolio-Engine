from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_engine.config import (
    AllocationsConfig,
    BacktestConfig,
    DataConfig,
    EngineConfig,
    ReportingConfig,
)
from portfolio_engine.models import BacktestResult
from portfolio_engine.reporting import write_report


def _config(output_dir: Path) -> EngineConfig:
    return EngineConfig(
        data=DataConfig(
            tickers=["A", "B"],
            start_date=pd.Timestamp("2024-01-01").date(),
            end_date=pd.Timestamp("2024-12-31").date(),
        ),
        allocations=AllocationsConfig(
            methods=["equal_weight", "min_variance", "risk_parity"],
            max_weight=0.8,
            allow_short=False,
            cov_jitter_eps=1e-8,
        ),
        backtest=BacktestConfig(
            rebalance_frequency="monthly",
            lookback_window=5,
            min_history_days=5,
            transaction_cost_bps=5.0,
            initial_capital=1000.0,
        ),
        reporting=ReportingConfig(output_dir=str(output_dir)),
    )


def _result(method: str) -> BacktestResult:
    idx = pd.bdate_range("2024-01-01", periods=5)
    equity = pd.Series(np.linspace(1000.0, 1030.0, len(idx)), index=idx)
    daily_returns = equity.pct_change().fillna(0.0)
    weights = pd.DataFrame(
        {
            "A": [0.5, 0.5, 0.4, 0.4, 0.4],
            "B": [0.5, 0.5, 0.6, 0.6, 0.6],
        },
        index=idx,
    )
    turnover = pd.Series([0.0, 0.0, 0.1, 0.0, 0.0], index=idx)
    costs = pd.Series([0.0, 0.0, 1.5, 0.0, 0.0], index=idx)
    return BacktestResult(
        method=method,
        equity_curve=equity,
        daily_returns=daily_returns,
        weights=weights,
        turnover=turnover,
        costs=costs,
    )


def test_write_report_exports_daily_turnover_and_costs(tmp_path: Path) -> None:
    output_dir = tmp_path / "reports"
    config = _config(output_dir)
    all_results = {
        "equal_weight": _result("equal_weight"),
        "min_variance": _result("min_variance"),
    }

    write_report(all_results, config)

    turnover_path = output_dir / "daily_turnover.csv"
    costs_path = output_dir / "daily_costs.csv"
    assert turnover_path.exists()
    assert costs_path.exists()

    turnover_df = pd.read_csv(turnover_path)
    costs_df = pd.read_csv(costs_path)
    assert {"date", "method", "turnover"} <= set(turnover_df.columns)
    assert {"date", "method", "cost"} <= set(costs_df.columns)
    assert sorted(turnover_df["method"].unique().tolist()) == ["equal_weight", "min_variance"]
    assert sorted(costs_df["method"].unique().tolist()) == ["equal_weight", "min_variance"]
