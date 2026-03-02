"""Snapshot generation utility for deterministic backtest runs."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from pathlib import Path
import argparse
import sys

from portfolio_engine.config import load_config
from portfolio_engine.data import clean_prices, download_prices


def main() -> int:
    """Generate a cleaned price snapshot from yfinance mode."""

    parser = argparse.ArgumentParser(description="Generate clean prices snapshot from yfinance.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    parser.add_argument(
        "--outdir",
        default="data/snapshots",
        help="Directory for generated snapshots (default: data/snapshots).",
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        data_cfg = replace(config.data, source="yfinance")
        raw_prices = download_prices(data_cfg)
        clean_df, _ = clean_prices(raw_prices, max_ffill_days=data_cfg.max_ffill_days)

        outdir = Path(args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d")
        outpath = outdir / f"clean_prices_{stamp}.csv"
        clean_df.to_csv(outpath, index_label="date")
        print(outpath)
        return 0
    except Exception as exc:
        print(f"Snapshot generation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
