from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_engine.analytics import compute_returns, rolling_cov


def test_compute_returns_simple_and_log() -> None:
    prices = pd.DataFrame({"A": [100.0, 110.0, 121.0]})
    simple = compute_returns(prices, method="simple")
    log = compute_returns(prices, method="log")

    assert np.isnan(simple.iloc[0, 0])
    assert simple.iloc[1, 0] == pytest.approx(0.1)
    assert simple.iloc[2, 0] == pytest.approx(0.1)

    expected_log = np.log(1.1)
    assert np.isnan(log.iloc[0, 0])
    assert log.iloc[1, 0] == pytest.approx(expected_log)
    assert log.iloc[2, 0] == pytest.approx(expected_log)


def test_rolling_cov_shape_and_no_nan() -> None:
    idx = pd.bdate_range("2024-01-01", periods=10)
    returns = pd.DataFrame(
        {
            "A": np.linspace(0.001, 0.010, 10),
            "B": np.linspace(0.002, 0.011, 10),
            "C": np.linspace(0.003, 0.012, 10),
        },
        index=idx,
    )
    cov = rolling_cov(returns, window=5)
    assert cov.shape == (3, 3)
    assert list(cov.index) == ["A", "B", "C"]
    assert list(cov.columns) == ["A", "B", "C"]
    assert not cov.isna().any().any()


def test_rolling_cov_insufficient_history_fails() -> None:
    idx = pd.bdate_range("2024-01-01", periods=3)
    returns = pd.DataFrame({"A": [0.01, 0.02, 0.03]}, index=idx)
    with pytest.raises(ValueError, match="Insufficient"):
        rolling_cov(returns, window=5)
