"""Backtest engine with strict no-lookahead rebalance timing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from portfolio_engine.allocation import (
    AllocationContext,
    Allocator,
    Constraints,
    constrained_equal_weight,
    enforce_constraints,
)
from portfolio_engine.analytics import compute_returns, rolling_cov
from portfolio_engine.config import EngineConfig
from portfolio_engine.models import BacktestResult


def map_month_end_rebalance_dates(index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    """Map calendar month-end dates to trading dates without forward mapping."""

    if len(index) == 0:
        return []

    month_ends = pd.date_range(start=index.min(), end=index.max(), freq="ME")
    mapped: list[pd.Timestamp] = []
    for month_end in month_ends:
        if month_end in index:
            mapped.append(month_end)
            continue
        prior = index[index < month_end]
        if len(prior) > 0:
            mapped.append(prior[-1])

    # Keep sorted unique order in case multiple month-ends map to one trading date.
    unique_mapped: list[pd.Timestamp] = []
    seen: set[pd.Timestamp] = set()
    for dt in mapped:
        if dt not in seen:
            unique_mapped.append(dt)
            seen.add(dt)
    return unique_mapped


def run_backtest(prices: pd.DataFrame, config: EngineConfig, allocator: Allocator) -> BacktestResult:
    """Run daily backtest with strict monthly rebalance/no-lookahead timing."""

    if prices.empty:
        raise ValueError("Cannot run backtest with empty price data.")

    prices = prices.sort_index()
    prices = prices[~prices.index.duplicated(keep="last")]
    if not prices.index.is_monotonic_increasing:
        raise ValueError("Price index must be monotonic increasing.")

    tickers = list(prices.columns)
    constraints = Constraints(
        max_weight=config.allocations.max_weight,
        allow_short=config.allocations.allow_short,
    )
    return_df = compute_returns(prices, method="simple").reindex(prices.index).fillna(0.0)
    rebalance_dates = map_month_end_rebalance_dates(prices.index)
    rebalance_set = set(rebalance_dates)

    equity_curve = pd.Series(index=prices.index, dtype=float)
    daily_returns = pd.Series(index=prices.index, dtype=float)
    turnover = pd.Series(index=prices.index, dtype=float)
    costs = pd.Series(index=prices.index, dtype=float)
    weights_hist = pd.DataFrame(index=prices.index, columns=tickers, dtype=float)

    current_weights = constrained_equal_weight(pd.Index(tickers), constraints.max_weight)
    equity_prev = float(config.backtest.initial_capital)

    for i, date in enumerate(prices.index):
        trade_cost = 0.0
        turn = 0.0
        is_rebalance = date in rebalance_set and i > 0

        if is_rebalance:
            as_of = prices.index[i - 1]
            history = return_df.loc[:as_of, tickers].dropna(how="any")
            if len(history) >= config.backtest.min_history_days:
                cov = rolling_cov(history, config.backtest.lookback_window)
                context = AllocationContext(
                    returns_window=history.tail(config.backtest.lookback_window),
                    cov=cov,
                    constraints=constraints,
                    method=allocator.method,
                    cov_jitter_eps=config.allocations.cov_jitter_eps,
                )
                candidate = allocator.allocate(context)
                candidate = enforce_constraints(candidate, constraints)

                turn = float(0.5 * np.abs(candidate.values - current_weights.values).sum())
                trade_cost = float(
                    equity_prev * (config.backtest.transaction_cost_bps / 10000.0) * turn
                )
                current_weights = candidate

        day_returns = return_df.loc[date, tickers].values.astype(float)
        port_ret = float(np.dot(current_weights.values, day_returns))
        base_value = max(0.0, equity_prev - trade_cost)
        equity_now = base_value * (1.0 + port_ret)

        weights_hist.loc[date] = current_weights.values
        daily_returns.loc[date] = port_ret
        turnover.loc[date] = turn
        costs.loc[date] = trade_cost
        equity_curve.loc[date] = equity_now
        equity_prev = equity_now

    return BacktestResult(
        method=allocator.method,
        equity_curve=equity_curve,
        daily_returns=daily_returns,
        weights=weights_hist,
        turnover=turnover,
        costs=costs,
        trades=None,
        rebalance_dates=rebalance_dates,
    )
