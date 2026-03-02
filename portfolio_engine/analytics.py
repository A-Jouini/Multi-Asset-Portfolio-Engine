"""Analytics helpers for returns and covariance."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_returns(prices: pd.DataFrame, method: str = "simple") -> pd.DataFrame:
    """Compute simple or log returns from price data."""

    if method == "simple":
        return prices.pct_change()
    if method == "log":
        return np.log(prices / prices.shift(1))
    raise ValueError(f"Unsupported returns method '{method}'.")


def rolling_cov(returns: pd.DataFrame, window: int) -> pd.DataFrame:
    """Compute covariance matrix on the latest complete window."""

    if window < 2:
        raise ValueError("window must be >= 2")

    cleaned = returns.dropna(how="any")
    if len(cleaned) < window:
        raise ValueError(
            f"Insufficient return history for covariance: need {window}, got {len(cleaned)}."
        )

    cov = cleaned.tail(window).cov()
    if cov.isna().any().any():
        raise ValueError("Covariance contains NaN values after windowing.")
    return cov
