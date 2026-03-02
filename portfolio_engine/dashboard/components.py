"""Reusable dashboard components and Plotly figure builders."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from portfolio_engine.dashboard.data_loader import DashboardData
from portfolio_engine.dashboard.utils import (
    compute_daily_returns,
    compute_drawdowns,
    compute_monthly_returns,
    compute_rolling_sharpe,
    compute_rolling_vol,
    monthly_heatmap_frame,
    style_rank_table,
)


def render_kpi_cards(metrics: pd.DataFrame) -> None:
    """Render KPI cards grouped per strategy."""

    for _, row in metrics.sort_values("method").iterrows():
        st.markdown(f"### {row['method']}")
        cols = st.columns(5)
        cols[0].metric("CAGR", f"{row['cagr']:.2%}")
        cols[1].metric("Sharpe", f"{row['sharpe']:.2f}")
        cols[2].metric("Max Drawdown", f"{row['max_drawdown']:.2%}")
        cols[3].metric("Avg Turnover", f"{row['avg_turnover']:.2%}")
        cols[4].metric("Total Costs", f"{row['total_costs']:,.2f}")


def render_ranked_table(metrics: pd.DataFrame) -> None:
    """Render conditionally styled strategy comparison table."""

    st.dataframe(style_rank_table(metrics), use_container_width=True)


def build_equity_figure(equity: pd.DataFrame, colors: dict[str, str]) -> go.Figure:
    """Build interactive equity curve figure."""

    fig = go.Figure()
    for method in equity.columns:
        fig.add_trace(
            go.Scatter(
                x=equity.index,
                y=equity[method],
                mode="lines",
                name=method,
                line={"color": colors.get(method)},
                hovertemplate="Date=%{x|%Y-%m-%d}<br>Value=%{y:,.2f}<extra>" + method + "</extra>",
            )
        )
    fig.update_layout(
        title="Equity Curves",
        xaxis_title="Date",
        yaxis_title="Portfolio Value",
        legend_title="Strategy",
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
    )
    return fig


def build_drawdown_figure(equity: pd.DataFrame, colors: dict[str, str]) -> go.Figure:
    """Build drawdown figure with linked time axis."""

    drawdowns = compute_drawdowns(equity)
    fig = go.Figure()
    for method in drawdowns.columns:
        fig.add_trace(
            go.Scatter(
                x=drawdowns.index,
                y=drawdowns[method],
                mode="lines",
                name=method,
                line={"color": colors.get(method)},
                hovertemplate="Date=%{x|%Y-%m-%d}<br>Drawdown=%{y:.2%}<extra>" + method + "</extra>",
            )
        )
    fig.update_layout(
        title="Drawdown Curves",
        xaxis_title="Date",
        yaxis_title="Drawdown",
        yaxis_tickformat=".0%",
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
    )
    fig.update_yaxes(zeroline=True, zerolinecolor="#cbd5e1")
    return fig


def build_rolling_sharpe_figure(
    equity: pd.DataFrame,
    colors: dict[str, str],
    window_days: int,
) -> go.Figure:
    """Build rolling Sharpe chart."""

    daily = compute_daily_returns(equity)
    rolling = compute_rolling_sharpe(daily, window_days)
    fig = go.Figure()
    for method in rolling.columns:
        fig.add_trace(
            go.Scatter(
                x=rolling.index,
                y=rolling[method],
                mode="lines",
                name=method,
                line={"color": colors.get(method)},
            )
        )
    fig.update_layout(
        title=f"Rolling Sharpe ({window_days} Trading Days)",
        xaxis_title="Date",
        yaxis_title="Sharpe",
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
    )
    return fig


def build_rolling_vol_figure(
    equity: pd.DataFrame,
    colors: dict[str, str],
    window_days: int,
) -> go.Figure:
    """Build rolling volatility chart."""

    daily = compute_daily_returns(equity)
    rolling = compute_rolling_vol(daily, window_days)
    fig = go.Figure()
    for method in rolling.columns:
        fig.add_trace(
            go.Scatter(
                x=rolling.index,
                y=rolling[method],
                mode="lines",
                name=method,
                line={"color": colors.get(method)},
            )
        )
    fig.update_layout(
        title=f"Rolling Volatility ({window_days} Trading Days)",
        xaxis_title="Date",
        yaxis_title="Annualized Volatility",
        yaxis_tickformat=".0%",
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
    )
    return fig


def build_monthly_heatmap(equity: pd.DataFrame, strategy: str) -> go.Figure:
    """Build monthly return heatmap for one strategy."""

    monthly = compute_monthly_returns(equity[[strategy]])
    heat = monthly_heatmap_frame(monthly[strategy] if strategy in monthly.columns else pd.Series())
    fig = px.imshow(
        heat,
        labels={"x": "Month", "y": "Year", "color": "Return"},
        color_continuous_scale="RdYlGn",
        color_continuous_midpoint=0.0,
        aspect="auto",
    )
    fig.update_layout(
        title=f"Monthly Return Heatmap: {strategy}",
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
    )
    fig.update_coloraxes(colorbar_tickformat=".0%")
    return fig


def build_weights_area_figure(weights: pd.DataFrame, strategy: str) -> go.Figure:
    """Build stacked area chart for strategy weights over time."""

    subset = weights[weights["method"] == strategy]
    pivot = (
        subset.pivot_table(index="date", columns="ticker", values="weight", aggfunc="last")
        .sort_index()
        .fillna(0.0)
    )

    fig = go.Figure()
    for ticker in pivot.columns:
        fig.add_trace(
            go.Scatter(
                x=pivot.index,
                y=pivot[ticker],
                mode="lines",
                stackgroup="one",
                name=ticker,
                hovertemplate="Date=%{x|%Y-%m-%d}<br>Weight=%{y:.2%}<extra>" + ticker + "</extra>",
            )
        )
    fig.update_layout(
        title=f"Weight Evolution: {strategy}",
        xaxis_title="Date",
        yaxis_title="Weight",
        yaxis_tickformat=".0%",
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
    )
    return fig


def build_monthly_turnover_figure(turnover: pd.DataFrame, colors: dict[str, str]) -> go.Figure:
    """Build monthly turnover bar chart."""

    monthly = (
        turnover.assign(month=turnover["date"].dt.to_period("M").dt.to_timestamp("M"))
        .groupby(["month", "method"], as_index=False)["turnover"]
        .sum()
    )
    fig = px.bar(
        monthly,
        x="month",
        y="turnover",
        color="method",
        barmode="group",
        color_discrete_map=colors,
        labels={"month": "Month", "turnover": "Turnover", "method": "Strategy"},
    )
    fig.update_layout(
        title="Monthly Turnover",
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
        legend_title="Strategy",
    )
    fig.update_yaxes(tickformat=".0%")
    return fig


def build_monthly_cost_figure(costs: pd.DataFrame, colors: dict[str, str]) -> go.Figure:
    """Build monthly transaction cost bar chart."""

    monthly = (
        costs.assign(month=costs["date"].dt.to_period("M").dt.to_timestamp("M"))
        .groupby(["month", "method"], as_index=False)["cost"]
        .sum()
    )
    fig = px.bar(
        monthly,
        x="month",
        y="cost",
        color="method",
        barmode="group",
        color_discrete_map=colors,
        labels={"month": "Month", "cost": "Cost", "method": "Strategy"},
    )
    fig.update_layout(
        title="Monthly Transaction Costs",
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
        legend_title="Strategy",
    )
    return fig


def build_cumulative_cost_figure(costs: pd.DataFrame, colors: dict[str, str]) -> go.Figure:
    """Build cumulative cost line chart."""

    ordered = costs.sort_values(["method", "date"]).copy()
    ordered["cumulative_cost"] = ordered.groupby("method")["cost"].cumsum()
    fig = px.line(
        ordered,
        x="date",
        y="cumulative_cost",
        color="method",
        color_discrete_map=colors,
        labels={"date": "Date", "cumulative_cost": "Cumulative Cost", "method": "Strategy"},
    )
    fig.update_layout(
        title="Cumulative Transaction Costs",
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
        legend_title="Strategy",
    )
    return fig


def render_winner_panel(metrics: pd.DataFrame) -> None:
    """Render objective-based winner cards."""

    by_method = metrics.set_index("method")
    best_growth = by_method["cagr"].idxmax()
    best_sharpe = by_method["sharpe"].idxmax()
    lowest_drawdown = by_method["max_drawdown"].idxmax()
    lowest_turnover = by_method["avg_turnover"].idxmin()

    cols = st.columns(4)
    cols[0].metric("Best for Growth", best_growth)
    cols[1].metric("Best Risk-Adjusted", best_sharpe)
    cols[2].metric("Lowest Drawdown", lowest_drawdown)
    cols[3].metric("Lowest Turnover", lowest_turnover)


def render_data_notes(data: DashboardData) -> None:
    """Render informational notes about inferred datasets."""

    if not data.notes:
        return
    for note in data.notes:
        st.info(note)
