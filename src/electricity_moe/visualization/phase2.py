"""Publication figures from a verified Phase 2 validation run."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from electricity_moe.evaluation.expert_metrics import ACTUAL, EXPERT_PREDICTIONS
from electricity_moe.features.expert_inputs import ISSUE


def save_figures(tables: dict[str, pd.DataFrame], output: Path) -> None:
    output.mkdir()
    sns.set_theme(style="whitegrid", context="paper", palette="colorblind")

    def save(fig, name, caption):
        fig.text(0.01, 0.01, caption, fontsize=8)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    joined = tables["validation_joined"]
    scores = tables["metrics"]
    overall = scores.loc[(scores["slice"] == "overall") & (scores["panel"] == "available")]
    experts = overall.loc[overall["model"].isin(EXPERT_PREDICTIONS)].set_index("model")
    series = joined.set_index(ISSUE)
    sample = series.loc[series.index < series.index[0] + pd.Timedelta(days=2)]
    ax = sample[[ACTUAL, *EXPERT_PREDICTIONS]].plot(figsize=(10, 4), linewidth=1)
    ax.set(xlabel="Forecast issuance (UTC)", ylabel="Price (EUR/MWh)")
    save(ax.figure, "forecast_paths", "First two calendar days of outer validation.")

    ax = experts[["mae", "rmse"]].plot.bar(figsize=(8, 4), rot=20)
    ax.set(xlabel="", ylabel="Error (EUR/MWh)")
    save(
        ax.figure, "expert_performance", "Aggregate outer-validation results for the five experts."
    )

    regimes = scores.loc[
        scores["slice"].str.startswith("quantile:")
        & scores["panel"].eq("available")
        & scores["model"].isin(EXPERT_PREDICTIONS)
    ]
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.heatmap(
        regimes.pivot(index="slice", columns="model", values="mae"),
        annot=True,
        fmt=".1f",
        ax=ax,
        cbar_kws={"label": "MAE (EUR/MWh)"},
    )
    save(fig, "regime_mae", "Overlapping regimes use thresholds fitted on the outer training fold.")

    shap = tables["shap"]
    if not shap.empty:
        magnitude = shap.assign(magnitude=shap["shap"].abs())
        group = magnitude.groupby(["forecast_id", "expert", "group"])["magnitude"].sum()
        ax = group.groupby(["expert", "group"]).mean().unstack().plot.bar(figsize=(9, 4), rot=20)
        ax.set(xlabel="", ylabel="Mean sum of |SHAP| (EUR/MWh)")
        save(ax.figure, "shap_feature_groups", "Additive attribution magnitude by feature family.")
        for expert, rows in magnitude.groupby("expert"):
            top = rows.groupby("feature")["magnitude"].mean().nlargest(12).index
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.stripplot(
                rows.loc[rows["feature"].isin(top)],
                x="shap",
                y="feature",
                order=list(top),
                jitter=False,
                alpha=0.25,
                size=2,
                ax=ax,
            )
            ax.set(xlabel="TreeSHAP contribution (EUR/MWh)", ylabel="")
            save(
                fig, f"shap_{expert}", "Attributions on evenly sampled outer-validation forecasts."
            )

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(
        tables["residual_correlation"].set_index("model"),
        vmin=-1,
        vmax=1,
        center=0,
        cmap="vlag",
        annot=True,
        fmt=".2f",
        ax=ax,
    )
    save(fig, "residual_correlation", "Pearson correlation of signed outer-validation errors.")
    ax = series[list(EXPERT_PREDICTIONS)].std(axis=1).resample("1D").mean().plot(figsize=(9, 3))
    ax.set(xlabel="UTC day", ylabel="Mean disagreement (EUR/MWh)")
    save(ax.figure, "disagreement", "Daily mean of the standard deviation across five forecasts.")

    for columns, measures, filename, ylabel, caption in (
        (
            ["oracle_prediction", "best_static_prediction", "equal_weight_prediction"],
            ["mae"],
            "oracle_comparison",
            "MAE (EUR/MWh)",
            "Hindsight oracle compared with the inner-validation-selected static expert.",
        ),
        (
            list(EXPERT_PREDICTIONS),
            ["negative_precision", "negative_recall", "negative_f1"],
            "negative_prices",
            "Score",
            "Negative price is defined by realized price below zero.",
        ),
        (
            list(EXPERT_PREDICTIONS),
            ["extreme_mae", "extreme_rmse"],
            "extreme_prices",
            "Error (EUR/MWh)",
            "Tail cutoffs come from the corresponding training fold.",
        ),
    ):
        ax = overall.set_index("model").loc[columns, measures].plot.bar(figsize=(9, 4), rot=20)
        ax.set(xlabel="", ylabel=ylabel)
        save(ax.figure, filename, caption)

    ablations = tables["ablations"]
    if not ablations.empty:
        weight = ablations.loc[ablations["variant"].str.startswith("alpha_")]
        ax = weight.groupby(["alpha", "expert"])["absolute_error"].mean().unstack().plot(marker="o")
        ax.set(xlabel="Weight strength", ylabel="MAE (EUR/MWh)")
        save(
            ax.figure,
            "weight_sensitivity",
            "Fixed tree parameters and varying specialization weights.",
        )
        ax = (
            ablations.groupby(["variant", "expert"])["absolute_error"]
            .mean()
            .unstack()
            .plot.bar(figsize=(10, 4), rot=35)
        )
        ax.set(xlabel="", ylabel="MAE (EUR/MWh)")
        save(
            ax.figure,
            "feature_ablations",
            "Outer-validation error after removing or restricting features.",
        )
