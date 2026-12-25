"""Local DE-LU electricity research dashboard."""

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard.components.data import artifact, evidence, receipt
from dashboard.pages import views

PAGES = (
    "Market overview",
    "Expert forecasts",
    "Adaptive decisions",
    "Battery operations",
    "Economics",
    "Research analysis",
    "Data and provenance",
)


def main():
    st.set_page_config(page_title="Intraday research", layout="wide")
    st.title("German intraday research")
    st.sidebar.header("Research runs")
    trading = Path(
        st.sidebar.text_input(
            "Economic run directory", os.getenv("MOE_TRADING_RUN", "artifacts/phase4/final")
        )
    )
    adaptive = Path(
        st.sidebar.text_input(
            "Adaptive run directory", os.getenv("MOE_ADAPTIVE_RUN", "artifacts/phase3/final")
        )
    )
    expert = Path(
        st.sidebar.text_input(
            "Expert run directory", os.getenv("MOE_EXPERT_RUN", "artifacts/phase2")
        )
    )
    page = st.sidebar.radio("View", PAGES)
    trade_meta, adaptive_meta, expert_meta = receipt(trading), receipt(adaptive), receipt(expert)
    st.caption(f"{evidence(trade_meta)} · {evidence(adaptive_meta)}")
    st.header(page)
    scored = artifact(adaptive, "scored")
    if not scored.empty:
        dates = pd.to_datetime(scored["forecast_issued_at"], utc=True).dt.date
        span = st.sidebar.date_input("Forecast issuance dates", (dates.min(), dates.max()))
        if isinstance(span, tuple) and len(span) == 2:
            scored = scored.loc[dates.between(*span)]

    def trade(name):
        return artifact(trading, name)

    if page == "Market overview":
        supplement = artifact(adaptive, "market_overview")
        views.market(scored, supplement if not supplement.empty else scored)
    elif page == "Expert forecasts":
        if not scored.empty:
            views.experts(scored)
    elif page == "Adaptive decisions":
        rows = artifact(adaptive, "decisions")
        if not rows.empty and not scored.empty:
            rows = rows.loc[rows["forecast_id"].isin(scored["forecast_id"])]
        views.decisions(rows)
    elif page == "Battery operations":
        dispatch = trade("dispatch")
        if not dispatch.empty:
            chosen = st.selectbox("Trading strategy", sorted(dispatch["strategy"].unique()))
            views.battery(trade, chosen)
    elif page == "Economics":
        views.economics(trade)
    elif page == "Research analysis":
        for directory, names in [
            (adaptive, ["evaluation", "statistical_tests", "ablations", "sensitivity"]),
            (expert, ["shap_summary"]),
            (trading, ["sensitivity", "break_even", "accuracy_economics"]),
        ]:
            for name in names:
                table = artifact(directory, name)
                if not table.empty:
                    st.subheader(name.replace("_", " ").capitalize())
                    if name == "evaluation":
                        views.regime_heatmap(table)
                    views.table(table)
    else:
        for label, meta in (
            ("Economic run", trade_meta),
            ("Adaptive run", adaptive_meta),
            ("Expert run", expert_meta),
        ):
            if meta:
                with st.expander(label):
                    st.json(meta)
        if not scored.empty:
            views.table(scored.isna().sum().rename("Missing observations").to_frame().reset_index())
        views.table(trade("coverage"))
    if not any((trade_meta, adaptive_meta, expert_meta)):
        st.info(
            "Select a saved research run in the sidebar. No audited results are available here."
        )


if __name__ == "__main__":
    main()
