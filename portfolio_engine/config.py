"""Configuration model and loader."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml

VALID_METHODS = {"equal_weight", "min_variance", "risk_parity"}


@dataclass(slots=True)
class DataConfig:
    """Data source and cleaning configuration."""

    tickers: list[str]
    start_date: date
    end_date: date
    price_field: str = "Adj Close"
    max_ffill_days: int = 5
    cache_dir: str = "reports/cache"
    source: str = "yfinance"
    snapshot_path: str | None = None


@dataclass(slots=True)
class AllocationsConfig:
    """Allocation strategy configuration."""

    methods: list[str]
    max_weight: float
    allow_short: bool = False
    cov_jitter_eps: float = 1e-8


@dataclass(slots=True)
class BacktestConfig:
    """Backtest execution configuration."""

    rebalance_frequency: str = "monthly"
    lookback_window: int = 60
    min_history_days: int = 60
    transaction_cost_bps: float = 0.0
    initial_capital: float = 1.0


@dataclass(slots=True)
class ReportingConfig:
    """Reporting output configuration."""

    output_dir: str = "reports"


@dataclass(slots=True)
class EngineConfig:
    """Top-level application configuration."""

    data: DataConfig
    allocations: AllocationsConfig
    backtest: BacktestConfig
    reporting: ReportingConfig


def _require(data: dict[str, Any], key: str, section: str) -> Any:
    if key not in data:
        raise ValueError(f"Missing required field '{section}.{key}'.")
    return data[key]


def _parse_date(value: Any, field_name: str) -> date:
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        raise ValueError(f"Field '{field_name}' must be a date string (YYYY-MM-DD).")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Field '{field_name}' has invalid date '{value}'.") from exc


def _parse_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"Field '{field_name}' must be a boolean.")


def _parse_str_list(value: Any, field_name: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"Field '{field_name}' must be a non-empty list.")
    if not all(isinstance(item, str) and item for item in value):
        raise ValueError(f"Field '{field_name}' must contain non-empty strings.")
    return value


def _validate_config(config: EngineConfig) -> None:
    if config.data.start_date >= config.data.end_date:
        raise ValueError("data.start_date must be earlier than data.end_date.")

    if not config.data.tickers:
        raise ValueError("data.tickers must not be empty.")
    if len(set(config.data.tickers)) != len(config.data.tickers):
        raise ValueError("data.tickers must be unique.")

    unknown_methods = set(config.allocations.methods) - VALID_METHODS
    if unknown_methods:
        names = ", ".join(sorted(unknown_methods))
        raise ValueError(f"allocations.methods contains unsupported methods: {names}.")

    if config.allocations.allow_short:
        raise ValueError("v1 requires allocations.allow_short=false.")

    if config.allocations.max_weight <= 0:
        raise ValueError("allocations.max_weight must be > 0.")

    if len(config.data.tickers) * config.allocations.max_weight < 1:
        raise ValueError("Infeasible cap: len(tickers) * max_weight must be >= 1.")

    if config.data.max_ffill_days < 0:
        raise ValueError("data.max_ffill_days must be >= 0.")

    if config.data.source not in {"yfinance", "snapshot"}:
        raise ValueError("data.source must be one of: yfinance, snapshot.")
    if config.data.source == "snapshot" and not config.data.snapshot_path:
        raise ValueError("data.snapshot_path is required when data.source='snapshot'.")

    if config.allocations.cov_jitter_eps <= 0:
        raise ValueError("allocations.cov_jitter_eps must be > 0.")

    if config.backtest.rebalance_frequency != "monthly":
        raise ValueError("v1 supports only backtest.rebalance_frequency='monthly'.")

    if config.backtest.lookback_window < 2:
        raise ValueError("backtest.lookback_window must be >= 2.")

    if config.backtest.min_history_days < config.backtest.lookback_window:
        raise ValueError("backtest.min_history_days must be >= backtest.lookback_window.")

    if config.backtest.initial_capital <= 0:
        raise ValueError("backtest.initial_capital must be > 0.")

    if config.backtest.transaction_cost_bps < 0:
        raise ValueError("backtest.transaction_cost_bps must be >= 0.")


def load_config(path: str | Path) -> EngineConfig:
    """Load and validate engine config from YAML file."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping.")

    raw_data = _require(raw, "data", "root")
    raw_allocations = _require(raw, "allocations", "root")
    raw_backtest = raw.get("backtest", {})
    raw_reporting = raw.get("reporting", {})

    if not isinstance(raw_data, dict):
        raise ValueError("Field 'data' must be a mapping.")
    if not isinstance(raw_allocations, dict):
        raise ValueError("Field 'allocations' must be a mapping.")
    if not isinstance(raw_backtest, dict):
        raise ValueError("Field 'backtest' must be a mapping.")
    if not isinstance(raw_reporting, dict):
        raise ValueError("Field 'reporting' must be a mapping.")

    data_config = DataConfig(
        tickers=_parse_str_list(_require(raw_data, "tickers", "data"), "data.tickers"),
        start_date=_parse_date(_require(raw_data, "start_date", "data"), "data.start_date"),
        end_date=_parse_date(_require(raw_data, "end_date", "data"), "data.end_date"),
        price_field=raw_data.get("price_field", "Adj Close"),
        max_ffill_days=int(raw_data.get("max_ffill_days", 5)),
        cache_dir=str(raw_data.get("cache_dir", "reports/cache")),
        source=str(raw_data.get("source", "yfinance")),
        snapshot_path=(
            str(raw_data["snapshot_path"]) if raw_data.get("snapshot_path") is not None else None
        ),
    )

    allocations_config = AllocationsConfig(
        methods=_parse_str_list(
            _require(raw_allocations, "methods", "allocations"), "allocations.methods"
        ),
        max_weight=float(_require(raw_allocations, "max_weight", "allocations")),
        allow_short=_parse_bool(raw_allocations.get("allow_short", False), "allocations.allow_short"),
        cov_jitter_eps=float(raw_allocations.get("cov_jitter_eps", 1e-8)),
    )

    lookback_window = int(raw_backtest.get("lookback_window", 60))
    backtest_config = BacktestConfig(
        rebalance_frequency=str(raw_backtest.get("rebalance_frequency", "monthly")),
        lookback_window=lookback_window,
        min_history_days=int(raw_backtest.get("min_history_days", lookback_window)),
        transaction_cost_bps=float(raw_backtest.get("transaction_cost_bps", 0.0)),
        initial_capital=float(raw_backtest.get("initial_capital", 1.0)),
    )

    reporting_config = ReportingConfig(
        output_dir=str(raw_reporting.get("output_dir", "reports")),
    )

    config = EngineConfig(
        data=data_config,
        allocations=allocations_config,
        backtest=backtest_config,
        reporting=reporting_config,
    )
    _validate_config(config)
    return config
