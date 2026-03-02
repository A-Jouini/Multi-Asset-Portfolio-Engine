"""Streamlit decision dashboard for portfolio engine outputs."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from portfolio_engine.dashboard.components import (
    build_cumulative_cost_figure,
    build_drawdown_figure,
    build_equity_figure,
    build_monthly_cost_figure,
    build_monthly_heatmap,
    build_monthly_turnover_figure,
    build_rolling_sharpe_figure,
    build_rolling_vol_figure,
    build_weights_area_figure,
    render_data_notes,
    render_kpi_cards,
    render_ranked_table,
    render_winner_panel,
)
from portfolio_engine.dashboard.data_loader import DashboardData, load_dashboard_data
from portfolio_engine.dashboard.styles import apply_styles
from portfolio_engine.dashboard.utils import export_dashboard_html, strategy_color_map


@st.cache_data(show_spinner=False)
def _cached_load(report_dir: str) -> DashboardData:
    return load_dashboard_data(report_dir)


def main() -> None:
    """Render dashboard application."""

    st.set_page_config(
        page_title="Portfolio Decision Dashboard",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_styles()

    st.title("Portfolio Decision Dashboard")
    st.caption("Interactive decision layer over generated portfolio engine artifacts.")

    with st.sidebar:
        st.header("Configuration")
        report_dir = st.text_input("Reports directory", value="reports")
        rolling_months = st.slider("Rolling window (months)", min_value=3, max_value=24, value=6)
        rolling_days = int(rolling_months * 21)
        st.divider()
        st.caption("Load dashboard from existing artifacts only (no backtest recomputation).")

    try:
        data = _cached_load(report_dir)
    except Exception as exc:
        st.error(f"Could not load dashboard data: {exc}")
        st.info("Run `python -m portfolio_engine.run --config configs/base.yaml` first.")
        return

    methods = data.metrics["method"].astype(str).tolist()
    colors = strategy_color_map(methods)
    render_data_notes(data)

    tabs = st.tabs(["Overview", "Risk", "Weights", "Costs"])

    with tabs[0]:
        st.subheader("KPI Cards")
        render_kpi_cards(data.metrics)
        st.subheader("Ranked Strategy Comparison")
        render_ranked_table(data.metrics)
        st.subheader("Winner by Objective")
        render_winner_panel(data.metrics)

        equity_fig = build_equity_figure(data.equity, colors)
        drawdown_fig = build_drawdown_figure(data.equity, colors)
        st.plotly_chart(equity_fig, use_container_width=True)
        st.plotly_chart(drawdown_fig, use_container_width=True)

    with tabs[1]:
        st.subheader("Regime Sensitivity")
        rolling_sharpe_fig = build_rolling_sharpe_figure(data.equity, colors, rolling_days)
        rolling_vol_fig = build_rolling_vol_figure(data.equity, colors, rolling_days)
        st.plotly_chart(rolling_sharpe_fig, use_container_width=True)
        st.plotly_chart(rolling_vol_fig, use_container_width=True)

        st.subheader("Monthly Return Heatmap")
        heatmap_strategy = st.selectbox(
            "Strategy for heatmap",
            options=methods,
            key="heatmap_strategy",
        )
        heatmap_fig = build_monthly_heatmap(data.equity, heatmap_strategy)
        st.plotly_chart(heatmap_fig, use_container_width=True)

    with tabs[2]:
        st.subheader("Allocation Stability")
        weight_strategy = st.selectbox(
            "Strategy for weights",
            options=methods,
            key="weight_strategy",
        )
        weights_fig = build_weights_area_figure(data.weights, weight_strategy)
        st.plotly_chart(weights_fig, use_container_width=True)

    with tabs[3]:
        st.subheader("Trading Friction")
        turnover_fig = build_monthly_turnover_figure(data.turnover, colors)
        cost_fig = build_monthly_cost_figure(data.costs, colors)
        cumulative_cost_fig = build_cumulative_cost_figure(data.costs, colors)
        st.plotly_chart(turnover_fig, use_container_width=True)
        st.plotly_chart(cost_fig, use_container_width=True)
        st.plotly_chart(cumulative_cost_fig, use_container_width=True)

    st.divider()
    export_col, _ = st.columns([1, 3])
    with export_col:
        if st.button("Export Static HTML Report", type="primary"):
            figures = [
                ("Equity Curves", build_equity_figure(data.equity, colors)),
                ("Drawdowns", build_drawdown_figure(data.equity, colors)),
                ("Rolling Sharpe", build_rolling_sharpe_figure(data.equity, colors, rolling_days)),
                ("Rolling Volatility", build_rolling_vol_figure(data.equity, colors, rolling_days)),
                ("Monthly Turnover", build_monthly_turnover_figure(data.turnover, colors)),
                ("Monthly Costs", build_monthly_cost_figure(data.costs, colors)),
                ("Cumulative Costs", build_cumulative_cost_figure(data.costs, colors)),
                (
                    f"Weights ({weight_strategy})",
                    build_weights_area_figure(data.weights, weight_strategy),
                ),
            ]
            output_path = Path(report_dir) / "dashboard.html"
            export_dashboard_html(output_path=output_path, metrics=data.metrics, figures=figures)
            st.success(f"Saved HTML report: {output_path}")


if __name__ == "__main__":
    main()
