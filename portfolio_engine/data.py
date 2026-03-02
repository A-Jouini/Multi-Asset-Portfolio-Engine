"""Data access, cleaning, and caching."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import pandas as pd

from portfolio_engine.config import DataConfig


def _normalize_index_and_order(prices: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Normalize index and enforce configured ticker order."""

    out = prices.copy()
    out = out.reindex(columns=tickers)
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_localize(None)
    out.index = pd.DatetimeIndex(out.index)
    return out


def _extract_price_frame(raw: pd.DataFrame, price_field: str) -> pd.DataFrame:
    """Extract requested price field from a yfinance result frame."""

    if raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = set(raw.columns.get_level_values(0))
        lvl1 = set(raw.columns.get_level_values(1))
        if price_field in lvl0:
            return raw[price_field].copy()
        if price_field in lvl1:
            return raw.xs(price_field, axis=1, level=1, drop_level=True).copy()
        return pd.DataFrame()

    if price_field in raw.columns:
        return raw[[price_field]].copy()
    return pd.DataFrame()


def _download_single_ticker(
    yf: Any,
    ticker: str,
    start: str,
    end: str,
    price_field: str,
    retries: int = 3,
    retry_delay_sec: float = 0.6,
) -> pd.Series | None:
    """Download one ticker with bounded retries and return price series."""

    last_exc: Exception | None = None
    for _ in range(retries):
        try:
            raw = yf.download(
                tickers=ticker,
                start=start,
                end=end,
                progress=False,
                auto_adjust=False,
                actions=False,
                threads=False,
            )
            extracted = _extract_price_frame(raw, price_field)
            if extracted.empty:
                time.sleep(retry_delay_sec)
                continue
            if ticker in extracted.columns:
                series = extracted[ticker]
            else:
                # Single-ticker calls often return one field column, not ticker-labeled.
                series = extracted.iloc[:, 0]
            series = series.rename(ticker)
            if series.dropna().empty:
                time.sleep(retry_delay_sec)
                continue
            return series
        except Exception as exc:  # pragma: no cover - external API failure path.
            last_exc = exc
            time.sleep(retry_delay_sec)
    if last_exc is not None:
        return None
    return None


def download_prices(config: DataConfig) -> pd.DataFrame:
    """Download raw prices and normalize columns/index shape."""

    try:
        import yfinance as yf
    except Exception as exc:  # pragma: no cover - dependency concern, not logic concern.
        raise ImportError("yfinance is required to download prices.") from exc

    start = str(config.start_date)
    end = str(config.end_date)
    prices = pd.DataFrame()

    try:
        raw_bulk = yf.download(
            tickers=config.tickers,
            start=start,
            end=end,
            progress=False,
            auto_adjust=False,
            actions=False,
            threads=False,
        )
        prices = _extract_price_frame(raw_bulk, config.price_field)
        if len(config.tickers) == 1 and not prices.empty and prices.shape[1] == 1:
            prices.columns = [config.tickers[0]]
    except Exception:
        prices = pd.DataFrame()

    if prices.empty and len(config.tickers) == 1:
        # Handle single-ticker shape edge case by direct fetch.
        single = _download_single_ticker(
            yf=yf,
            ticker=config.tickers[0],
            start=start,
            end=end,
            price_field=config.price_field,
        )
        if single is not None:
            prices = single.to_frame()

    prices = _normalize_index_and_order(prices, config.tickers)

    missing_tickers = [
        ticker
        for ticker in config.tickers
        if ticker not in prices.columns or prices[ticker].dropna().empty
    ]

    recovered: dict[str, pd.Series] = {}
    for ticker in missing_tickers:
        series = _download_single_ticker(
            yf=yf,
            ticker=ticker,
            start=start,
            end=end,
            price_field=config.price_field,
        )
        if series is not None:
            recovered[ticker] = series

    for ticker, series in recovered.items():
        prices[ticker] = series

    prices = _normalize_index_and_order(prices, config.tickers)

    unrecovered = [ticker for ticker in config.tickers if prices[ticker].dropna().empty]
    if unrecovered:
        failed = ", ".join(unrecovered)
        raise ValueError(
            f"Failed to download usable price data for ticker(s): {failed}. "
            "Try rerunning, changing tickers, or reducing date range."
        )

    return prices


def clean_prices(prices: pd.DataFrame, max_ffill_days: int = 5) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean prices with limited forward fill and strict NaN dropping."""

    cleaned = prices.copy()
    cleaned = cleaned.sort_index()
    cleaned = cleaned[~cleaned.index.duplicated(keep="last")]
    if getattr(cleaned.index, "tz", None) is not None:
        cleaned.index = cleaned.index.tz_localize(None)
    cleaned = cleaned.astype(float)
    cleaned = cleaned.ffill(limit=max_ffill_days)
    before_rows = len(cleaned)
    cleaned = cleaned.dropna(how="any")
    dropped_rows = before_rows - len(cleaned)
    cleaned = cleaned.astype(float)

    metadata: dict[str, Any] = {
        "input_rows": int(before_rows),
        "output_rows": int(len(cleaned)),
        "dropped_rows": int(dropped_rows),
        "effective_start": str(cleaned.index.min().date()) if not cleaned.empty else None,
        "effective_end": str(cleaned.index.max().date()) if not cleaned.empty else None,
        "max_ffill_days": int(max_ffill_days),
    }
    return cleaned, metadata


def load_snapshot_prices(config: DataConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load cleaned prices from a snapshot file and validate schema."""

    if not config.snapshot_path:
        raise ValueError("data.snapshot_path is required for snapshot mode.")
    path = Path(config.snapshot_path)
    if not path.exists():
        raise FileNotFoundError(f"Snapshot file does not exist: {path}")

    if path.suffix.lower() == ".parquet":
        frame = pd.read_parquet(path)
        if not isinstance(frame.index, pd.DatetimeIndex):
            if "date" in frame.columns:
                frame = frame.set_index("date")
            else:
                raise ValueError("Snapshot parquet must have DatetimeIndex or a 'date' column.")
    else:
        frame = pd.read_csv(path, index_col=0)

    frame.index = pd.to_datetime(frame.index, errors="coerce")
    frame = frame[~frame.index.isna()]
    if frame.empty:
        raise ValueError("Snapshot data has no valid dates.")

    missing = [ticker for ticker in config.tickers if ticker not in frame.columns]
    if missing:
        names = ", ".join(missing)
        raise ValueError(f"Snapshot missing ticker columns: {names}")

    prices = frame[config.tickers].copy()
    prices = _normalize_index_and_order(prices, config.tickers)
    start = pd.Timestamp(config.start_date)
    end = pd.Timestamp(config.end_date)
    prices = prices[(prices.index >= start) & (prices.index < end)]
    cleaned, metadata = clean_prices(prices, max_ffill_days=config.max_ffill_days)

    if cleaned.empty:
        raise ValueError("Snapshot produced empty cleaned dataset.")
    if cleaned.isna().any().any():
        raise ValueError("Snapshot contains unresolved NaN values after cleaning.")

    metadata["source"] = "snapshot"
    metadata["snapshot_path"] = str(path)
    return cleaned, metadata


def cache_prices(
    raw_prices: pd.DataFrame,
    clean_prices_df: pd.DataFrame,
    metadata: dict[str, Any],
    cache_dir: str,
) -> None:
    """Persist raw/clean prices and metadata to cache path."""

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    raw_prices.to_csv(cache_path / "raw_prices.csv")
    clean_prices_df.to_csv(cache_path / "clean_prices.csv")
    (cache_path / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
