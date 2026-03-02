"""Load dashboard artifacts from reports output directory."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


REQUIRED_METRICS_COLUMNS = {
    "method",
    "cagr",
    "ann_vol",
    "sharpe",
    "max_drawdown",
    "avg_turnover",
    "total_costs",
}


@dataclass(slots=True)
class DashboardData:
    """In-memory representation of dashboard data sources."""

    report_dir: Path
    metrics: pd.DataFrame
    equity: pd.DataFrame
    weights: pd.DataFrame
    turnover: pd.DataFrame | None
    costs: pd.DataFrame | None
    notes: list[str]


def load_dashboard_data(report_dir: str | Path) -> DashboardData:
    """Load all dashboard data and perform schema validation."""

    base = Path(report_dir)
    if not base.exists():
        raise FileNotFoundError(f"Reports directory does not exist: {base}")

    notes: list[str] = []
    metrics = _load_metrics(base / "metrics.csv")
    equity = _load_equity(base / "equity_curves.csv")
    weights = _load_weights(base)
    methods = metrics["method"].astype(str).tolist()

    turnover = _load_optional_timeseries(
        base=base,
        candidates=["turnover.csv", "daily_turnover.csv"],
        methods=methods,
        value_name="turnover",
    )
    costs = _load_optional_timeseries(
        base=base,
        candidates=["costs.csv", "daily_costs.csv", "transaction_costs.csv"],
        methods=methods,
        value_name="cost",
    )

    if turnover is None:
        turnover = _derive_turnover_from_weights(weights)
        notes.append("Turnover file not found; using turnover estimated from weight changes.")

    if costs is None:
        costs = _estimate_costs_from_turnover(turnover, metrics)
        notes.append(
            "Cost file not found; using monthly cost estimate from turnover share and total_costs."
        )

    return DashboardData(
        report_dir=base,
        metrics=metrics,
        equity=equity,
        weights=weights,
        turnover=turnover,
        costs=costs,
        notes=notes,
    )


def _load_metrics(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required file missing: {path}")
    metrics = pd.read_csv(path)
    missing = REQUIRED_METRICS_COLUMNS - set(metrics.columns)
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"metrics.csv is missing required columns: {names}")
    metrics = metrics.copy()
    metrics["method"] = metrics["method"].astype(str)
    numeric_cols = [col for col in REQUIRED_METRICS_COLUMNS if col != "method"]
    for col in numeric_cols:
        metrics[col] = pd.to_numeric(metrics[col], errors="coerce")
    if metrics["method"].duplicated().any():
        raise ValueError("metrics.csv has duplicate method rows.")
    return metrics.sort_values("method").reset_index(drop=True)


def _load_equity(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required file missing: {path}")
    equity = pd.read_csv(path)
    if "date" not in equity.columns:
        first = equity.columns[0]
        equity = equity.rename(columns={first: "date"})
    if "date" not in equity.columns:
        raise ValueError("equity_curves.csv must contain a date column.")
    if len(equity.columns) < 2:
        raise ValueError("equity_curves.csv must include at least one strategy column.")
    equity["date"] = pd.to_datetime(equity["date"], errors="coerce")
    if equity["date"].isna().all():
        raise ValueError("equity_curves.csv has no valid dates.")
    equity = equity.dropna(subset=["date"]).sort_values("date")
    value_cols = [col for col in equity.columns if col != "date"]
    for col in value_cols:
        equity[col] = pd.to_numeric(equity[col], errors="coerce")
    equity = equity.set_index("date")
    return equity


def _load_weights(base: Path) -> pd.DataFrame:
    parquet_path = base / "weights.parquet"
    csv_path = base / "weights.csv"

    weights: pd.DataFrame
    if parquet_path.exists():
        try:
            weights = pd.read_parquet(parquet_path)
        except Exception:
            if not csv_path.exists():
                raise ValueError("weights.parquet exists but could not be read, and no weights.csv.")
            weights = pd.read_csv(csv_path)
    elif csv_path.exists():
        weights = pd.read_csv(csv_path)
    else:
        raise FileNotFoundError("Required weights file missing: weights.parquet or weights.csv.")

    required = {"method", "date", "ticker", "weight"}
    if required - set(weights.columns):
        raise ValueError("Weights file must contain columns: method,date,ticker,weight.")

    out = weights.copy()
    out["method"] = out["method"].astype(str)
    out["ticker"] = out["ticker"].astype(str)
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["weight"] = pd.to_numeric(out["weight"], errors="coerce")
    out = out.dropna(subset=["method", "ticker", "date", "weight"])
    if out.empty:
        raise ValueError("Weights data is empty after parsing.")
    return out.sort_values(["method", "date", "ticker"]).reset_index(drop=True)


def _load_optional_timeseries(
    base: Path,
    candidates: list[str],
    methods: list[str],
    value_name: str,
) -> pd.DataFrame | None:
    for filename in candidates:
        path = base / filename
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        normalized = _normalize_timeseries(frame, methods=methods, value_name=value_name)
        if normalized is not None:
            return normalized
    return None


def _normalize_timeseries(
    frame: pd.DataFrame,
    methods: list[str],
    value_name: str,
) -> pd.DataFrame | None:
    if frame.empty:
        return None

    out = frame.copy()
    lower_map = {col.lower(): col for col in out.columns}
    date_col = lower_map.get("date") or lower_map.get("datetime")
    method_col = lower_map.get("method") or lower_map.get("strategy")

    # Long format: [date, method, value]
    if date_col and method_col:
        value_col = None
        for candidate in [value_name, "value"]:
            key = lower_map.get(candidate.lower())
            if key is not None:
                value_col = key
                break
        if value_col is None:
            return None
        long_df = out[[date_col, method_col, value_col]].rename(
            columns={date_col: "date", method_col: "method", value_col: value_name}
        )
    else:
        # Wide format: date + method columns.
        date_col = date_col or out.columns[0]
        wide = out.rename(columns={date_col: "date"}).copy()
        metric_cols = [col for col in wide.columns if col != "date"]
        if not metric_cols:
            return None
        long_df = wide.melt(id_vars=["date"], var_name="method", value_name=value_name)

    long_df["date"] = pd.to_datetime(long_df["date"], errors="coerce")
    long_df["method"] = long_df["method"].astype(str)
    long_df[value_name] = pd.to_numeric(long_df[value_name], errors="coerce")
    long_df = long_df.dropna(subset=["date", "method", value_name])
    if long_df.empty:
        return None

    # Keep only recognized methods if possible.
    filtered = long_df[long_df["method"].isin(methods)]
    if not filtered.empty:
        long_df = filtered
    return long_df.sort_values(["method", "date"]).reset_index(drop=True)


def _derive_turnover_from_weights(weights: pd.DataFrame) -> pd.DataFrame:
    records: list[pd.DataFrame] = []
    for method, chunk in weights.groupby("method"):
        pivot = (
            chunk.pivot_table(index="date", columns="ticker", values="weight", aggfunc="last")
            .sort_index()
            .fillna(0.0)
        )
        turnover = 0.5 * pivot.diff().abs().sum(axis=1).fillna(0.0)
        records.append(
            pd.DataFrame(
                {"date": turnover.index, "method": method, "turnover": turnover.values}
            )
        )
    out = pd.concat(records, ignore_index=True)
    return out.sort_values(["method", "date"]).reset_index(drop=True)


def _estimate_costs_from_turnover(turnover: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    cost_rows: list[pd.DataFrame] = []
    total_cost_map = metrics.set_index("method")["total_costs"].to_dict()
    for method, chunk in turnover.groupby("method"):
        ts = chunk.sort_values("date").copy()
        total_cost = float(total_cost_map.get(method, 0.0))
        total_turn = float(ts["turnover"].sum())
        if total_turn > 0:
            ts["cost"] = total_cost * ts["turnover"] / total_turn
        else:
            ts["cost"] = 0.0
        cost_rows.append(ts[["date", "method", "cost"]])
    out = pd.concat(cost_rows, ignore_index=True)
    return out.sort_values(["method", "date"]).reset_index(drop=True)
