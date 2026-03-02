from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from portfolio_engine.config import load_config


def _base_config_dict() -> dict:
    return {
        "data": {
            "tickers": ["AAA", "BBB", "CCC"],
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
            "price_field": "Adj Close",
            "max_ffill_days": 5,
            "cache_dir": "reports/cache",
            "source": "yfinance",
            "snapshot_path": None,
        },
        "allocations": {
            "methods": ["equal_weight", "min_variance", "risk_parity"],
            "max_weight": 0.6,
            "allow_short": False,
            "cov_jitter_eps": 1e-8,
        },
        "backtest": {
            "rebalance_frequency": "monthly",
            "lookback_window": 5,
            "transaction_cost_bps": 5.0,
            "initial_capital": 1000.0,
        },
        "reporting": {"output_dir": "reports"},
    }


def _write_config(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_load_valid_config(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, _base_config_dict())
    config = load_config(config_path)
    assert config.data.max_ffill_days == 5
    assert config.allocations.cov_jitter_eps == pytest.approx(1e-8)
    assert config.allocations.allow_short is False


def test_missing_field_fails(tmp_path: Path) -> None:
    payload = _base_config_dict()
    del payload["allocations"]["max_weight"]
    config_path = _write_config(tmp_path, payload)
    with pytest.raises(ValueError, match="allocations.max_weight"):
        load_config(config_path)


def test_infeasible_cap_fails(tmp_path: Path) -> None:
    payload = _base_config_dict()
    payload["allocations"]["max_weight"] = 0.2
    config_path = _write_config(tmp_path, payload)
    with pytest.raises(ValueError, match="Infeasible cap"):
        load_config(config_path)


def test_invalid_max_ffill_days_fails(tmp_path: Path) -> None:
    payload = _base_config_dict()
    payload["data"]["max_ffill_days"] = -1
    config_path = _write_config(tmp_path, payload)
    with pytest.raises(ValueError, match="max_ffill_days"):
        load_config(config_path)


def test_invalid_cov_jitter_fails(tmp_path: Path) -> None:
    payload = _base_config_dict()
    payload["allocations"]["cov_jitter_eps"] = 0
    config_path = _write_config(tmp_path, payload)
    with pytest.raises(ValueError, match="cov_jitter_eps"):
        load_config(config_path)


def test_invalid_min_history_days_fails(tmp_path: Path) -> None:
    payload = _base_config_dict()
    payload["backtest"]["lookback_window"] = 10
    payload["backtest"]["min_history_days"] = 5
    config_path = _write_config(tmp_path, payload)
    with pytest.raises(ValueError, match="min_history_days"):
        load_config(config_path)


def test_invalid_data_source_fails(tmp_path: Path) -> None:
    payload = _base_config_dict()
    payload["data"]["source"] = "unknown"
    config_path = _write_config(tmp_path, payload)
    with pytest.raises(ValueError, match="data.source"):
        load_config(config_path)


def test_snapshot_source_requires_path(tmp_path: Path) -> None:
    payload = _base_config_dict()
    payload["data"]["source"] = "snapshot"
    payload["data"]["snapshot_path"] = None
    config_path = _write_config(tmp_path, payload)
    with pytest.raises(ValueError, match="snapshot_path"):
        load_config(config_path)
