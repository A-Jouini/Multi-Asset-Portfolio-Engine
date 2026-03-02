"""Reporting utilities for results export and summary metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from portfolio_engine.config import EngineConfig
from portfolio_engine.models import BacktestResult


def compute_metrics(result: BacktestResult) -> dict[str, Any]:
    """Compute performance metrics for one backtest result."""

    equity = result.equity_curve.dropna()
    daily = result.daily_returns.dropna()
    if equity.empty:
        return {
            "method": result.method,
            "cagr": np.nan,
            "ann_vol": np.nan,
            "sharpe": np.nan,
            "max_drawdown": np.nan,
            "avg_turnover": np.nan,
            "total_costs": np.nan,
        }

    start_val = float(equity.iloc[0])
    end_val = float(equity.iloc[-1])
    n_periods = max(len(daily), 1)
    cagr = np.nan
    if start_val > 0 and end_val > 0:
        cagr = (end_val / start_val) ** (252.0 / n_periods) - 1.0

    ann_vol = float(daily.std(ddof=0) * np.sqrt(252.0)) if len(daily) else np.nan
    daily_std = float(daily.std(ddof=0)) if len(daily) else np.nan
    sharpe = np.nan
    if daily_std and daily_std > 0:
        sharpe = float((daily.mean() / daily_std) * np.sqrt(252.0))

    drawdown = equity / equity.cummax() - 1.0
    max_drawdown = float(drawdown.min()) if len(drawdown) else np.nan

    return {
        "method": result.method,
        "cagr": float(cagr),
        "ann_vol": float(ann_vol),
        "sharpe": float(sharpe),
        "max_drawdown": max_drawdown,
        "avg_turnover": float(result.turnover.mean()),
        "total_costs": float(result.costs.sum()),
    }


def write_report(all_results: dict[str, BacktestResult], config: EngineConfig) -> None:
    """Write CSV/plot/markdown reports for all methods."""

    output_dir = Path(config.reporting.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.DataFrame([compute_metrics(res) for res in all_results.values()])
    metrics_df = metrics_df.sort_values("method").reset_index(drop=True)
    metrics_df.to_csv(output_dir / "metrics.csv", index=False)

    equity_df = pd.DataFrame(
        {method: result.equity_curve for method, result in all_results.items()}
    ).sort_index()
    equity_df.to_csv(output_dir / "equity_curves.csv", index_label="date")

    turnover_df = _stack_series_by_method(
        series_by_method={method: result.turnover for method, result in all_results.items()},
        value_name="turnover",
    )
    turnover_df.to_csv(output_dir / "daily_turnover.csv", index=False)

    costs_df = _stack_series_by_method(
        series_by_method={method: result.costs for method, result in all_results.items()},
        value_name="cost",
    )
    costs_df.to_csv(output_dir / "daily_costs.csv", index=False)

    weight_rows: list[pd.DataFrame] = []
    for method, result in all_results.items():
        temp = result.weights.copy().reset_index(names="date")
        melted = temp.melt(id_vars=["date"], var_name="ticker", value_name="weight")
        melted.insert(0, "method", method)
        weight_rows.append(melted)
    weights_df = pd.concat(weight_rows, ignore_index=True)

    parquet_path = output_dir / "weights.parquet"
    try:
        weights_df.to_parquet(parquet_path, index=False)
    except Exception:
        weights_df.to_csv(output_dir / "weights.csv", index=False)

    _write_plots(equity_df, output_dir)
    _write_markdown_report(metrics_df, output_dir)


def _stack_series_by_method(
    series_by_method: dict[str, pd.Series],
    value_name: str,
) -> pd.DataFrame:
    """Convert per-method daily series into long-form table."""

    rows: list[pd.DataFrame] = []
    for method, series in series_by_method.items():
        frame = series.rename(value_name).to_frame().reset_index(names="date")
        frame.insert(0, "method", method)
        rows.append(frame)
    out = pd.concat(rows, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["date"]).sort_values(["method", "date"]).reset_index(drop=True)
    return out


def _write_plots(equity_df: pd.DataFrame, output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    for col in equity_df.columns:
        ax.plot(equity_df.index, equity_df[col], label=col)
    ax.set_title("Equity Curves")
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio Value")
    ax.legend()
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "equity_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    for col in equity_df.columns:
        drawdown = equity_df[col] / equity_df[col].cummax() - 1.0
        ax.plot(equity_df.index, drawdown, label=col)
    ax.set_title("Drawdowns")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    ax.legend()
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "drawdowns.png", dpi=150)
    plt.close(fig)


def _write_markdown_report(metrics_df: pd.DataFrame, output_dir: Path) -> None:
    if metrics_df.empty:
        content = "# Portfolio Engine Report\n\nNo results generated.\n"
        (output_dir / "report.md").write_text(content, encoding="utf-8")
        return

    best_sharpe = metrics_df.sort_values("sharpe", ascending=False).iloc[0]
    best_cagr = metrics_df.sort_values("cagr", ascending=False).iloc[0]

    try:
        metrics_table = metrics_df.to_markdown(index=False)
    except Exception:
        metrics_table = metrics_df.to_string(index=False)

    lines = [
        "# Portfolio Engine Report",
        "",
        f"Best Sharpe: **{best_sharpe['method']}** ({best_sharpe['sharpe']:.4f})",
        f"Best CAGR: **{best_cagr['method']}** ({best_cagr['cagr']:.4%})",
        "",
        "## Metrics",
        "",
        metrics_table,
        "",
    ]
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
