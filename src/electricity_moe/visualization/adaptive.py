"""Phase 3 research figures rendered from an empirical replay bundle."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from electricity_moe.evaluation.expert_metrics import EXPERT_PREDICTIONS
from electricity_moe.features.expert_inputs import ISSUE
from electricity_moe.models.sample_weighting import EXPERT_NAMES


def save_figures(tables: dict[str, pd.DataFrame], path: Path) -> None:
    path.mkdir()
    sns.set_theme(style="whitegrid", context="paper", palette="colorblind")

    def save(ax, name, ylabel, caption):
        ax.set_ylabel(ylabel)
        ax.figure.text(0.02, 0.01, caption, fontsize=8)
        ax.figure.tight_layout(rect=(0, 0.04, 1, 1))
        ax.figure.savefig(path / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(ax.figure)

    scored = tables["scored"].sort_values(ISSUE)
    series = scored.set_index(ISSUE)
    sample = series.loc[series.index < series.index[0] + pd.Timedelta(days=2)]
    for cols, name in (
        (["actual_price", "B04", "B12", "B13"], "adaptive_forecasts"),
        (list(EXPERT_PREDICTIONS), "expert_forecasts"),
    ):
        ax = sample[cols].plot(figsize=(10, 4), linewidth=1)
        save(ax, name, "EUR/MWh", "First two calendar days of evaluation (UTC).")
    ax = sample[[f"{name}_relevance" for name in EXPERT_NAMES]].plot(figsize=(10, 3))
    save(ax, "relevance", "Suitability input", "Causal Phase 2 relevance, on a zero-to-one scale.")
    decisions = tables["decisions"]
    hard = decisions.loc[decisions["strategy_id"].eq("B12")].set_index(ISSUE)
    soft = decisions.loc[decisions["strategy_id"].eq("B13")].set_index(ISSUE)
    hard_sample, soft_sample = (
        hard.loc[hard.index.isin(sample.index)],
        soft.loc[soft.index.isin(sample.index)],
    )
    _, ax = plt.subplots(figsize=(10, 3))
    encoded = hard_sample["selected_expert"].map({k: i for i, k in enumerate(EXPERT_NAMES)})
    ax.scatter(hard_sample.index, encoded, s=12)
    ax.set_yticks(range(len(EXPERT_NAMES)), labels=EXPERT_NAMES)
    save(ax, "hard_selection", "Selected expert", "Combined hard policy in the opening sample.")
    weights = pd.DataFrame(
        soft_sample["soft_expert_weights"].tolist(), index=soft_sample.index, columns=EXPERT_NAMES
    )
    ax = weights.plot.area(figsize=(10, 3), ylim=(0, 1))
    save(ax, "soft_weights", "Mixture weight", "Combined soft policy in the opening sample.")
    alert = decisions.loc[decisions["strategy_id"].eq("B14")].set_index(ISSUE)
    ax = alert["drift_alert"].astype(int).plot(figsize=(10, 3), drawstyle="steps-post")
    save(ax, "drift_timeline", "Active alert", "Outcome-based CUSUM alert and response window.")
    ewma = pd.DataFrame(hard["ewma_expert_errors"].tolist(), index=hard.index, columns=EXPERT_NAMES)
    ax = ewma.plot(figsize=(10, 4), linewidth=0.8)
    save(ax, "expert_error_evolution", "EWMA absolute error (EUR/MWh)", "Updated on label release.")
    switched = hard["selected_expert"].ne(hard["previous_expert"]) & hard["previous_expert"].notna()
    ax = switched.resample("1D").sum().plot(figsize=(10, 3), x_compat=True)
    save(ax, "switch_frequency", "Switches per UTC day", "Changes in the combined hard policy.")
    evaluation = tables["evaluation"]
    reg = evaluation.loc[
        evaluation["slice"].isin(EXPERT_NAMES)
        & evaluation["strategy_id"].isin(["B05", "B06", "B12", "B13", "oracle_prediction"])
    ]
    _, ax = plt.subplots(figsize=(8, 4))
    sns.heatmap(
        reg.pivot(index="slice", columns="strategy_id", values="mae"), annot=True, fmt=".1f", ax=ax
    )
    save(ax, "regime_performance", "Regime", "MAE by overlapping validation regime (EUR/MWh).")
    paired = series[["actual_price", "B04", "B12", "B13"]].dropna()
    loss = paired[["B04", "B12", "B13"]].sub(paired["actual_price"], axis=0).abs()
    ax = loss.cumsum().plot(figsize=(10, 4))
    save(
        ax,
        "cumulative_loss",
        "Cumulative absolute error",
        "Common scored forecasts throughout evaluation.",
    )
    ax = (
        loss[["B12", "B13"]]
        .rsub(loss["B04"], axis=0)
        .resample("1D")
        .mean()
        .plot(figsize=(10, 3), x_compat=True)
    )
    save(
        ax,
        "adaptive_gain",
        "Daily gain (EUR/MWh)",
        "Positive values favor the adaptive policy over B04.",
    )

    for prefix, filename in (
        ("window_hours", "window_sensitivity"),
        ("penalty", "penalty_sensitivity"),
    ):
        if "sensitivity" not in tables:
            break
        candidates = tables["sensitivity"]
        rows = candidates.loc[candidates["strategy_id"].str.startswith(prefix + "=")].copy()
        if not rows.empty:
            rows[["setting", "architecture"]] = rows["strategy_id"].str.split("/", expand=True)
            rows["parameter"] = rows["setting"].str.split("=").str[-1].astype(float)
            ax = rows.pivot(index="parameter", columns="architecture", values="mae").plot(
                marker="o"
            )
            save(
                ax,
                filename,
                "MAE (EUR/MWh)",
                "One-at-a-time sensitivity on paired validation outcomes.",
            )
            if prefix == "window_hours":
                _, ax = plt.subplots(figsize=(7, 4))
                sns.heatmap(
                    rows.set_index("strategy_id")[
                        [
                            "switching_share",
                            "mean_turnover",
                            "mean_entropy",
                            "drift_active_share",
                        ]
                    ],
                    annot=True,
                    fmt=".2f",
                    ax=ax,
                )
                save(
                    ax,
                    "window_behavior",
                    "Window and policy",
                    "Validation stability and concentration.",
                )
                response = rows.dropna(subset=["mean_alert_response_minutes"])
                if not response.empty:
                    ax = response.pivot(
                        index="parameter",
                        columns="architecture",
                        values="mean_alert_response_minutes",
                    ).plot(marker="o")
                    save(
                        ax,
                        "window_response_time",
                        "Minutes after alert",
                        "Mean observed response among noncensored validation alerts.",
                    )
    tests = tables["statistical_tests"]
    if not tests.empty:
        overall = tests.loc[tests["slice"].eq("overall")].dropna(subset=["mae_low", "mae_high"])
        if not overall.empty:
            _, ax = plt.subplots(figsize=(8, 4))
            y = np.arange(len(overall))
            ax.hlines(y, overall["mae_low"], overall["mae_high"])
            ax.scatter(overall["mae_diff"], y)
            ax.axvline(0, color="grey")
            ax.set_yticks(
                y,
                labels=overall.apply(
                    lambda r: f"{r['strategy']} vs {r['baseline']}, {r['block_days']}d", axis=1
                ),
            )
            ax.set_xlabel("Paired MAE difference (EUR/MWh)")
            save(ax, "benchmark_intervals", "", "Circular moving-block 95% bootstrap intervals.")
    if "ablations" in tables and not tables["ablations"].empty:
        table = tables["ablations"]
        ax = table.groupby("strategy_id")["mae"].mean().sort_values().plot.barh(figsize=(9, 6))
        ax.set_xlabel("Mean fold MAE (EUR/MWh)")
        save(
            ax, "ablations", "", "Development fold means with arm-level coverage in the data table."
        )
    if not paired.empty:
        gain = (loss["B04"] - loss["B13"]).resample("1D").mean().dropna()
        days = [("lowest_gain", gain.idxmin()), ("highest_gain", gain.idxmax())]
        for label, day in days:
            window = paired.loc[(paired.index >= day) & (paired.index < day + pd.Timedelta(days=1))]
            ax = window.plot(figsize=(9, 4))
            save(
                ax,
                f"case_{label}",
                "EUR/MWh",
                f"{day.date()} UTC, selected by {label.replace('_', ' ')} versus B04.",
            )
