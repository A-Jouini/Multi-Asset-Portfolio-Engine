"""CLI runner for portfolio engine v1."""

from __future__ import annotations

import argparse
import sys

from portfolio_engine.allocation import Allocator
from portfolio_engine.backtest import run_backtest
from portfolio_engine.config import load_config
from portfolio_engine.data import cache_prices, clean_prices, download_prices, load_snapshot_prices
from portfolio_engine.reporting import compute_metrics, write_report


def main() -> int:
    """Run full pipeline and write reports."""

    parser = argparse.ArgumentParser(description="Run multi-asset portfolio engine v1.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        if config.data.source == "snapshot":
            clean_df, metadata = load_snapshot_prices(config.data)
            raw_prices = clean_df.copy()
        else:
            raw_prices = download_prices(config.data)
            clean_df, metadata = clean_prices(raw_prices, config.data.max_ffill_days)
        cache_prices(raw_prices, clean_df, metadata, config.data.cache_dir)

        all_results = {}
        for method in config.allocations.methods:
            allocator = Allocator(method)
            all_results[method] = run_backtest(clean_df, config, allocator)

        write_report(all_results, config)
        metrics = [compute_metrics(res) for res in all_results.values()]
        best_sharpe = max(metrics, key=lambda item: item["sharpe"])
        best_cagr = max(metrics, key=lambda item: item["cagr"])
        print(f"Best Sharpe: {best_sharpe['method']} ({best_sharpe['sharpe']:.4f})")
        print(f"Best CAGR: {best_cagr['method']} ({best_cagr['cagr']:.4%})")
        return 0
    except Exception as exc:
        print(f"Pipeline failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
