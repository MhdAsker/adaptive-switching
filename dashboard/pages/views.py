"""Time-series and research inspection views."""

import json

import altair as alt
import pandas as pd
import streamlit as st

COLORS = ["#187773", "#315CB5", "#9E4E10", "#7D56A6", "#9C464D", "#334155"]
EXPERTS = ["wind", "solar", "scarcity", "momentum", "interaction"]


def lines(frame, x, columns, unit):
    used = [c for c in columns if c in frame and frame[c].notna().any()]
    if frame.empty or x not in frame or not used:
        return
    data = frame[[x, *used]].sort_values(x).melt(id_vars=x, var_name="Series", value_name="Value")
    graph = (
        alt.Chart(data)
        .mark_line()
        .encode(
            x=alt.X(f"{x}:T", title="Time (UTC)"),
            y=alt.Y("Value:Q", title=unit),
            color=alt.Color("Series:N", scale=alt.Scale(range=COLORS)),
            tooltip=[alt.Tooltip(f"{x}:T"), "Series:N", alt.Tooltip("Value:Q", format=".2f")],
        )
        .properties(height=270)
        .interactive()
    )
    with alt.data_transformers.disable_max_rows():
        st.altair_chart(graph, use_container_width=True)


def table(frame):
    if not frame.empty:
        st.dataframe(frame, hide_index=True, use_container_width=True)


def regime_heatmap(frame):
    fields = {"slice", "strategy_id", "mae"}
    if fields <= set(frame):
        data = frame.loc[
            frame["slice"].isin([*EXPERTS, "high_residual_load"])
            & frame["strategy_id"].isin(["B04", "B05", "B12", "B13", "oracle_prediction"])
        ]
        if not data.empty:
            plot = (
                alt.Chart(data)
                .mark_rect()
                .encode(
                    x=alt.X("strategy_id:N", title="Forecast"),
                    y=alt.Y("slice:N", title="Regime"),
                    color=alt.Color(
                        "mae:Q", title="MAE (EUR/MWh)", scale=alt.Scale(scheme="tealblues")
                    ),
                    tooltip=["slice:N", "strategy_id:N", "mae:Q", "n:Q"],
                )
                .properties(height=230)
            )
            st.altair_chart(plot, use_container_width=True)


def market(scored, supplementary):
    if not supplementary.empty:
        lines(
            supplementary,
            "delivery_start",
            [
                "wind_forecast_mw",
                "solar_forecast_mw",
                "load_forecast_mw",
                "residual_load_mw",
            ],
            "Power (MW)",
        )
        lines(supplementary, "delivery_start", ["price_volatility"], "Volatility (EUR/MWh)")
    lines(scored, "delivery_start", ["actual_price", "day_ahead_prediction"], "Price (EUR/MWh)")
    if not scored.empty and "actual_price" in scored:
        tails = scored["actual_price"].lt(0)
        if {"extreme_low", "extreme_high"} <= set(scored):
            tails |= scored["actual_price"].lt(scored["extreme_low"]) | scored["actual_price"].gt(
                scored["extreme_high"]
            )
        table(
            scored.loc[
                tails,
                [
                    c
                    for c in ["delivery_start", "actual_price", "extreme_low", "extreme_high"]
                    if c in scored
                ],
            ]
        )


def experts(scored):
    selected = st.multiselect(
        "Forecast series",
        [*(f"{x}_prediction" for x in EXPERTS), "B04", "B12", "B13"],
        default=["B04", "B12", "B13"],
    )
    lines(scored, "forecast_issued_at", ["actual_price", *selected], "Price (EUR/MWh)")
    if "actual_price" in scored:
        errors = scored.copy()
        for col in set(selected) & set(errors):
            errors[col] = errors[col] - errors["actual_price"]
        lines(errors, "forecast_issued_at", selected, "Forecast error (EUR/MWh)")


def decisions(data):
    if data.empty:
        return
    policy = st.selectbox("Adaptive strategy", sorted(data["strategy_id"].unique()))
    selected = data.loc[data["strategy_id"].eq(policy)].copy()

    def decode(value):
        return json.loads(value) if isinstance(value, str) else value

    for group, unit in (
        ("soft_expert_weights", "Weight"),
        ("rolling_expert_errors", "MAE (EUR/MWh)"),
        ("regime_relevance_scores", "Relevance"),
        ("combined_expert_scores", "Score"),
    ):
        if group in selected:
            numbers = pd.DataFrame(selected[group].map(decode).tolist(), columns=EXPERTS)
            numbers["forecast_issued_at"] = selected["forecast_issued_at"].to_numpy()
            lines(numbers, "forecast_issued_at", EXPERTS, unit)
    if "performance_state" in selected:
        rmse = [[entry.get("rmse") for entry in decode(v)] for v in selected["performance_state"]]
        series = pd.DataFrame(rmse, columns=EXPERTS)
        series["forecast_issued_at"] = selected["forecast_issued_at"].to_numpy()
        lines(series, "forecast_issued_at", EXPERTS, "RMSE (EUR/MWh)")
    log_columns = ["forecast_issued_at", "selected_expert", "drift_alert", "switching_reason"]
    table(selected[log_columns])
    key = st.selectbox("Inspect forecast ID", selected["forecast_id"].unique())
    info = selected.loc[selected["forecast_id"].eq(key)].iloc[0].to_dict()
    st.json({k: str(v) if isinstance(v, pd.Timestamp) else v for k, v in info.items()})


def battery(get, chosen):
    dispatch = get("dispatch")
    if dispatch.empty:
        return
    part = dispatch.loc[dispatch["strategy"].eq(chosen)]
    lines(part, "delivery_start", ["energy_start", "energy_end"], "Stored energy (MWh)")
    lines(part, "delivery_start", ["charge_mw", "discharge_mw", "committed_mw"], "Power (MW)")
    for name in ("commitments", "orders", "outstanding", "fills"):
        artifact = get(name)
        if not artifact.empty:
            st.subheader(name.title())
            table(artifact.loc[artifact["strategy"].eq(chosen)])


def economics(get):
    series = get("daily")
    if not series.empty:
        values = series.pivot(
            index="day", columns="strategy", values="cumulative_eur"
        ).reset_index()
        lines(values, "day", list(values.columns[1:]), "Cumulative inventory-adjusted P&L (EUR)")
    for name in ("summary", "daily", "monthly", "economic_tests", "regime_economics"):
        frame = get(name)
        if not frame.empty:
            st.subheader(name.replace("_", " ").capitalize())
            table(frame)
