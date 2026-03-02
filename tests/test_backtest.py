from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_engine.allocation import AllocationContext, Allocator, Constraints, enforce_constraints
from portfolio_engine.analytics import compute_returns, rolling_cov
from portfolio_engine.backtest import run_backtest
from portfolio_engine.config import (
    AllocationsConfig,
    BacktestConfig,
    DataConfig,
    EngineConfig,
    ReportingConfig,
)


def _make_config(
    tickers: list[str],
    transaction_cost_bps: float = 5.0,
    lookback_window: int = 5,
    min_history_days: int | None = None,
    max_weight: float = 0.8,
) -> EngineConfig:
    if min_history_days is None:
        min_history_days = lookback_window
    return EngineConfig(
        data=DataConfig(
            tickers=tickers,
            start_date=pd.Timestamp("2024-01-01").date(),
            end_date=pd.Timestamp("2024-12-31").date(),
            max_ffill_days=5,
        ),
        allocations=AllocationsConfig(
            methods=["equal_weight", "min_variance", "risk_parity"],
            max_weight=max_weight,
            allow_short=False,
            cov_jitter_eps=1e-8,
        ),
        backtest=BacktestConfig(
            rebalance_frequency="monthly",
            lookback_window=lookback_window,
            min_history_days=min_history_days,
            transaction_cost_bps=transaction_cost_bps,
            initial_capital=1000.0,
        ),
        reporting=ReportingConfig(output_dir="reports"),
    )


def _synthetic_prices() -> pd.DataFrame:
    idx = pd.bdate_range("2024-01-01", "2024-03-29")
    n = len(idx)
    return pd.DataFrame(
        {
            "A": 100.0 * np.cumprod(1.0 + np.linspace(0.0005, 0.0015, n)),
            "B": 90.0 * np.cumprod(1.0 + np.linspace(0.0003, 0.0010, n)),
            "C": 110.0 * np.cumprod(1.0 + np.linspace(0.0001, 0.0008, n)),
        },
        index=idx,
    )


def test_backtest_smoke_outputs_and_index_validity() -> None:
    prices = _synthetic_prices()
    config = _make_config(tickers=list(prices.columns), transaction_cost_bps=5.0, lookback_window=5)
    result = run_backtest(prices, config, Allocator("equal_weight"))

    assert not result.equity_curve.empty
    assert list(result.weights.index) == list(prices.index)
    assert list(result.turnover.index) == list(prices.index)
    assert list(result.costs.index) == list(prices.index)
    assert np.allclose(result.weights.sum(axis=1).values, 1.0, atol=1e-8)
    assert np.all(result.weights.values <= config.allocations.max_weight + 1e-10)


def test_backtest_cost_impact_is_non_positive() -> None:
    prices = _synthetic_prices()
    config_no_cost = _make_config(list(prices.columns), transaction_cost_bps=0.0, lookback_window=5)
    config_with_cost = _make_config(list(prices.columns), transaction_cost_bps=100.0, lookback_window=5)

    result_no_cost = run_backtest(prices, config_no_cost, Allocator("min_variance"))
    result_with_cost = run_backtest(prices, config_with_cost, Allocator("min_variance"))

    assert result_with_cost.equity_curve.iloc[-1] <= result_no_cost.equity_curve.iloc[-1] + 1e-8


def test_lookahead_trap_uses_as_of_t_minus_1_weights() -> None:
    idx = pd.bdate_range("2024-01-15", "2024-02-20")
    prices = pd.DataFrame(index=idx, columns=["A", "B", "C"], dtype=float)
    prices["A"] = 100.0
    prices["B"] = 100.0
    prices["C"] = 100.0

    for i, dt in enumerate(idx):
        prices.loc[dt, "A"] *= 1 + (0.001 * i)
        prices.loc[dt, "B"] *= 1 + (0.0003 * i)
        prices.loc[dt, "C"] *= 1 + (0.0002 * i)

    rebalance_day = pd.Timestamp("2024-01-31")
    prev_day = idx[idx.get_loc(rebalance_day) - 1]
    prices.loc[rebalance_day, "A"] = prices.loc[prev_day, "A"] * 1.30

    config = _make_config(list(prices.columns), transaction_cost_bps=5.0, lookback_window=5, max_weight=0.85)
    allocator = Allocator("min_variance")
    simple_returns = compute_returns(prices, method="simple").fillna(0.0)
    constraints = Constraints(max_weight=config.allocations.max_weight, allow_short=False)

    cov_tm1 = rolling_cov(simple_returns.loc[:prev_day], window=config.backtest.lookback_window)
    cov_t = rolling_cov(simple_returns.loc[:rebalance_day], window=config.backtest.lookback_window)

    ctx_tm1 = AllocationContext(
        returns_window=simple_returns.loc[:prev_day].dropna(how="any").tail(config.backtest.lookback_window),
        cov=cov_tm1,
        constraints=constraints,
        method="min_variance",
        cov_jitter_eps=config.allocations.cov_jitter_eps,
    )
    ctx_t = AllocationContext(
        returns_window=simple_returns.loc[:rebalance_day]
        .dropna(how="any")
        .tail(config.backtest.lookback_window),
        cov=cov_t,
        constraints=constraints,
        method="min_variance",
        cov_jitter_eps=config.allocations.cov_jitter_eps,
    )

    w_tm1 = enforce_constraints(allocator.allocate(ctx_tm1), constraints)
    w_t = enforce_constraints(allocator.allocate(ctx_t), constraints)
    assert np.max(np.abs(w_tm1.values - w_t.values)) > 0.05

    result = run_backtest(prices, config, allocator)
    w_bt = result.weights.loc[rebalance_day]
    assert np.allclose(w_bt.values, w_tm1.values, atol=1e-6)
    assert np.max(np.abs(w_bt.values - w_t.values)) > 0.05
