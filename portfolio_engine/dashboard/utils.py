"""Utility functions for dashboard transformations and export."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.io as pio


MONTH_LABELS = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "May",
    6: "Jun",
    7: "Jul",
    8: "Aug",
    9: "Sep",
    10: "Oct",
    11: "Nov",
    12: "Dec",
}


def strategy_color_map(methods: list[str]) -> dict[str, str]:
    """Build deterministic color mapping for strategies."""

    palette = [
        "#1F77B4",
        "#2CA02C",
        "#FF7F0E",
        "#D62728",
        "#17BECF",
        "#8C564B",
    ]
    return {method: palette[i % len(palette)] for i, method in enumerate(sorted(methods))}


def compute_daily_returns(equity: pd.DataFrame) -> pd.DataFrame:
    """Compute simple daily returns from equity curves."""

    return equity.sort_index().pct_change().dropna(how="all")


def compute_drawdowns(equity: pd.DataFrame) -> pd.DataFrame:
    """Compute drawdown series from equity curves."""

    eq = equity.sort_index()
    return eq.div(eq.cummax()).sub(1.0)


def compute_rolling_sharpe(daily_returns: pd.DataFrame, window_days: int) -> pd.DataFrame:
    """Compute rolling annualized Sharpe ratio."""

    mean = daily_returns.rolling(window_days).mean()
    std = daily_returns.rolling(window_days).std(ddof=0)
    sharpe = mean.div(std).mul(252.0**0.5)
    return sharpe


def compute_rolling_vol(daily_returns: pd.DataFrame, window_days: int) -> pd.DataFrame:
    """Compute rolling annualized volatility."""

    return daily_returns.rolling(window_days).std(ddof=0).mul(252.0**0.5)


def compute_monthly_returns(equity: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly simple returns from equity curves."""

    monthly = equity.sort_index().resample("ME").last().pct_change()
    return monthly.dropna(how="all")


def monthly_heatmap_frame(monthly_returns: pd.Series) -> pd.DataFrame:
    """Pivot monthly returns into Year x Month matrix."""

    clean = monthly_returns.dropna()
    if clean.empty:
        return pd.DataFrame(columns=list(MONTH_LABELS.values()))

    frame = pd.DataFrame(
        {
            "year": clean.index.year,
            "month": clean.index.month,
            "return": clean.values,
        }
    )
    pivot = frame.pivot(index="year", columns="month", values="return")
    pivot = pivot.reindex(columns=sorted(MONTH_LABELS.keys()))
    pivot = pivot.rename(columns=MONTH_LABELS)
    return pivot


def style_rank_table(metrics: pd.DataFrame) -> pd.io.formats.style.Styler:
    """Apply best/worst conditional formatting for ranked table."""

    direction = {
        "cagr": "max",
        "sharpe": "max",
        "max_drawdown": "max",
        "avg_turnover": "min",
        "total_costs": "min",
    }
    cols = [col for col in direction if col in metrics.columns]

    def _style_column(col: pd.Series) -> list[str]:
        if col.name not in direction:
            return ["" for _ in range(len(col))]
        best_val = col.max() if direction[col.name] == "max" else col.min()
        worst_val = col.min() if direction[col.name] == "max" else col.max()
        styles: list[str] = []
        for value in col:
            if pd.isna(value):
                styles.append("")
            elif value == best_val:
                styles.append("background-color: #E8F6EC; color: #166534; font-weight: 600;")
            elif value == worst_val:
                styles.append("background-color: #FDECEC; color: #991B1B;")
            else:
                styles.append("")
        return styles

    return (
        metrics.style.format(
            {
                "cagr": "{:.2%}",
                "ann_vol": "{:.2%}",
                "sharpe": "{:.2f}",
                "max_drawdown": "{:.2%}",
                "avg_turnover": "{:.2%}",
                "total_costs": "{:,.2f}",
            }
        )
        .apply(_style_column, subset=cols)
        .hide(axis="index")
    )


def export_dashboard_html(
    output_path: Path,
    metrics: pd.DataFrame,
    figures: list[tuple[str, object]],
) -> Path:
    """Export self-contained HTML report with table and key figures."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    html_parts = [
        "<html><head><meta charset='utf-8'><title>Portfolio Decision Dashboard</title>",
        "<style>body{font-family:Arial,sans-serif;background:#fff;margin:28px;}h1,h2{color:#0f172a;}table{border-collapse:collapse;width:100%;margin:16px 0;}th,td{border:1px solid #e2e8f0;padding:8px;text-align:right;}th:first-child,td:first-child{text-align:left;}th{background:#f8fafc;}</style>",
        "</head><body>",
        "<h1>Portfolio Decision Dashboard</h1>",
        "<h2>Metrics</h2>",
        metrics.to_html(index=False, float_format=lambda x: f"{x:,.4f}"),
    ]
    for idx, (title, fig) in enumerate(figures):
        include_js = True if idx == 0 else False
        html_parts.append(f"<h2>{title}</h2>")
        html_parts.append(
            pio.to_html(fig, include_plotlyjs=include_js, full_html=False, default_width="100%")
        )

    html_parts.append("</body></html>")
    output_path.write_text("\n".join(html_parts), encoding="utf-8")
    return output_path
