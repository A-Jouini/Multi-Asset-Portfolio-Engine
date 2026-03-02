from __future__ import annotations

from pathlib import Path

import yaml

from portfolio_engine.run import main as run_main


def test_snapshot_mode_runs_without_network(
    monkeypatch,
    tmp_path: Path,
) -> None:
    fixture = Path(__file__).parent / "fixtures" / "clean_prices_snapshot.csv"
    report_dir = tmp_path / "reports"
    cache_dir = tmp_path / "cache"

    config_payload = {
        "data": {
            "source": "snapshot",
            "snapshot_path": str(fixture),
            "tickers": ["AAA", "BBB", "CCC"],
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
            "price_field": "Adj Close",
            "max_ffill_days": 5,
            "cache_dir": str(cache_dir),
        },
        "allocations": {
            "methods": ["equal_weight", "min_variance", "risk_parity"],
            "max_weight": 0.7,
            "allow_short": False,
            "cov_jitter_eps": 1e-8,
        },
        "backtest": {
            "rebalance_frequency": "monthly",
            "lookback_window": 5,
            "min_history_days": 5,
            "transaction_cost_bps": 5.0,
            "initial_capital": 1000.0,
        },
        "reporting": {"output_dir": str(report_dir)},
    }
    cfg = tmp_path / "snapshot.yaml"
    cfg.write_text(yaml.safe_dump(config_payload), encoding="utf-8")

    def _fail_download(*_args, **_kwargs):
        raise AssertionError("download_prices must not be called in snapshot mode")

    monkeypatch.setattr("portfolio_engine.run.download_prices", _fail_download)
    monkeypatch.setattr("sys.argv", ["run", "--config", str(cfg)])

    code = run_main()
    assert code == 0
    assert (report_dir / "metrics.csv").exists()
    assert (report_dir / "equity_curves.csv").exists()
