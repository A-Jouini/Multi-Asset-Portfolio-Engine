"""Typed result models for portfolio engine v1."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass(slots=True)
class BacktestResult:
    """Container for one allocator backtest result."""

    method: str
    equity_curve: pd.Series
    daily_returns: pd.Series
    weights: pd.DataFrame
    turnover: pd.Series
    costs: pd.Series
    trades: pd.DataFrame | None = None
    rebalance_dates: list[pd.Timestamp] = field(default_factory=list)
