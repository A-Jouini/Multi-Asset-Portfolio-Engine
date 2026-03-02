from __future__ import annotations

import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from portfolio_engine.config import DataConfig
from portfolio_engine.data import download_prices


def _config() -> DataConfig:
    return DataConfig(
        tickers=["AAA", "BBB"],
        start_date=pd.Timestamp("2024-01-01").date(),
        end_date=pd.Timestamp("2024-01-10").date(),
        price_field="Adj Close",
        max_ffill_days=5,
        cache_dir="reports/cache",
    )


def test_download_prices_recovers_missing_ticker_via_single_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    idx = pd.bdate_range("2024-01-01", periods=5)

    bulk_cols = pd.MultiIndex.from_product([["Adj Close"], ["AAA", "BBB"]])
    bulk = pd.DataFrame(index=idx, columns=bulk_cols, dtype=float)
    bulk[("Adj Close", "AAA")] = [100, 101, 102, 103, 104]
    bulk[("Adj Close", "BBB")] = [None, None, None, None, None]

    single_bbb = pd.DataFrame({"Adj Close": [50, 50.5, 51, 51.5, 52]}, index=idx)

    def fake_download(**kwargs):  # noqa: ANN003
        tickers = kwargs["tickers"]
        if isinstance(tickers, list):
            return bulk
        if tickers == "BBB":
            return single_bbb
        if tickers == "AAA":
            return pd.DataFrame({"Adj Close": [100, 101, 102, 103, 104]}, index=idx)
        return pd.DataFrame()

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(download=fake_download))
    out = download_prices(_config())

    assert list(out.columns) == ["AAA", "BBB"]
    assert out["AAA"].dropna().shape[0] == 5
    assert out["BBB"].dropna().shape[0] == 5


def test_download_prices_raises_with_unrecovered_tickers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    idx = pd.bdate_range("2024-01-01", periods=3)

    bulk_cols = pd.MultiIndex.from_product([["Adj Close"], ["AAA", "BBB"]])
    bulk = pd.DataFrame(index=idx, columns=bulk_cols, dtype=float)
    bulk[("Adj Close", "AAA")] = [100, 101, 102]
    bulk[("Adj Close", "BBB")] = [None, None, None]

    def fake_download(**kwargs):  # noqa: ANN003
        tickers = kwargs["tickers"]
        if isinstance(tickers, list):
            return bulk
        return pd.DataFrame()  # Single-fetch recovery always fails.

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(download=fake_download))

    with pytest.raises(ValueError, match="BBB"):
        download_prices(_config())
