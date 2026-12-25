"""Export architecture schematics and reproduce figures/tables from saved research runs."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def export(fig, root, name):
    root.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(root / f"{name}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def diagram(root, name, title, labels):
    fig, ax = plt.subplots(figsize=(11, 2.3))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(0.02, 0.87, title, fontsize=15, color="#183342", weight="bold")
    xpos = [0.12 + i * 0.76 / (len(labels) - 1) for i in range(len(labels))]
    for i, (x, label) in enumerate(zip(xpos, labels, strict=True)):
        if i:
            ax.annotate(
                "",
                (x - 0.095, 0.43),
                (xpos[i - 1] + 0.095, 0.43),
                arrowprops={"arrowstyle": "->", "color": "#647688"},
            )
        ax.text(
            x,
            0.43,
            label,
            ha="center",
            va="center",
            fontsize=10,
            color="#153746",
            bbox={"boxstyle": "round,pad=.65", "edgecolor": "#218079", "facecolor": "#E6F3F0"},
        )
    export(fig, root, name)
    pd.DataFrame({"position": range(len(labels)), "label": labels}).to_csv(
        root / f"{name}.csv", index=False
    )


def diagrams(root):
    diagram(
        root,
        "research_architecture",
        "Forecasting and economic evaluation",
        [
            "Audited data\nand vintages",
            "Five XGBoost\nexperts",
            "Online gate\nand replay",
            "Battery dispatch\nand settlement",
        ],
    )
    diagram(
        root,
        "forecast_timeline",
        "15-minute product and feedback",
        [
            "D - 60 min\nIssue forecast",
            "D - 30 min\nVWAP window closes",
            "Provider delay\nTarget observable",
            "D to D + 15 min\nPhysical delivery",
        ],
    )
    diagram(
        root,
        "expert_specialization",
        "Specialized feature families",
        [
            "Wind\nrevisions",
            "Solar\nramps",
            "Demand\nand scarcity",
            "Market\nmomentum",
            "Fundamental\ninteractions",
        ],
    )
    diagram(
        root,
        "battery_architecture",
        "Rolling-horizon trading and control",
        [
            "Available\nforecast vintages",
            "Commitments\nand battery state",
            "MILP\norders",
            "Execution and\ndelivery ledger",
        ],
    )


def series(root, data, name, x, y, ylabel, group="strategy", bar=False):
    if data.empty or not {x, y} <= set(data):
        return
    fig, ax = plt.subplots(figsize=(7.8, 3.2))
    if group in data and not bar:
        for label, rows in data.groupby(group):
            ax.plot(rows[x], rows[y], label=label, linewidth=1.15)
        ax.legend(ncols=3, fontsize=8)
    elif bar:
        ax.bar(data[x].astype(str), data[y], color="#187773")
        ax.tick_params(axis="x", labelrotation=25)
    else:
        ax.scatter(data[x], data[y], color="#187773")
    ax.set(ylabel=ylabel, xlabel=x.replace("_", " "))
    ax.grid(axis="y", alpha=0.2)
    export(fig, root, name)
    data.to_csv(root / f"{name}.csv", index=False)


def economic_figures(root, tables):
    table = tables.get("daily", pd.DataFrame())
    summary = tables.get("summary", pd.DataFrame())
    if not table.empty and "status" in summary:
        completed = summary.loc[summary["status"].eq("complete"), "strategy"]
        table = table.loc[table["strategy"].isin(completed)]
    series(root, table, "cumulative_profit", "day", "cumulative_eur", "Profit (EUR)")
    if not summary.empty and "status" in summary:
        summary = summary.loc[summary["status"].eq("complete")]
    series(
        root,
        summary,
        "risk_return",
        "daily_volatility_eur",
        "average_daily_eur",
        "Mean daily profit (EUR)",
        group="",
    )
    interval = tables.get("dispatch", pd.DataFrame())
    if not interval.empty:
        interval = interval.loc[
            interval["delivery_start"] < interval["delivery_start"].min() + pd.Timedelta(days=1)
        ]
    series(root, interval, "state_of_charge", "delivery_start", "energy_end", "Stored energy (MWh)")
    series(root, interval, "charging_power", "delivery_start", "charge_mw", "Charging power (MW)")
    series(
        root,
        interval,
        "discharging_power",
        "delivery_start",
        "discharge_mw",
        "Discharge power (MW)",
    )
    series(
        root,
        tables.get("accuracy_economics", pd.DataFrame()),
        "accuracy_and_profit",
        "mae",
        "profit_eur",
        "Paired-coverage profit (EUR)",
        group="",
    )
    regimes = tables.get("regime_economics", pd.DataFrame())
    heatmap(root, regimes, "economic_regimes", "regime", "strategy", "profit_eur")
    sensitivity = tables.get("sensitivity", pd.DataFrame())
    if not sensitivity.empty:
        sensitivity = sensitivity.assign(
            scenario=sensitivity["factor"] + " " + sensitivity["value"].astype(str)
        )
    heatmap(root, sensitivity, "profit_sensitivity", "scenario", "strategy", "increment_vs_T04_eur")


def heatmap(root, data, name, rows, columns, values):
    if data.empty or not {rows, columns, values} <= set(data) or data[values].isna().all():
        return
    grid = data.pivot_table(index=rows, columns=columns, values=values)
    fig, ax = plt.subplots(figsize=(9, max(3, 0.23 * len(grid))))
    img = ax.imshow(grid.to_numpy(), cmap="RdBu_r", aspect="auto")
    ax.set_yticks(range(len(grid)), grid.index)
    ax.set_xticks(range(len(grid.columns)), grid.columns, rotation=35, ha="right")
    fig.colorbar(img, ax=ax, label=values.replace("_", " "))
    export(fig, root, name)
    grid.to_csv(root / f"{name}.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", type=Path, default=Path("paper/figures"))
    parser.add_argument("--tables", type=Path, default=Path("paper/tables"))
    parser.add_argument("--phase2", type=Path)
    parser.add_argument("--phase3", type=Path)
    parser.add_argument("--phase4", type=Path)
    args = parser.parse_args()
    diagrams(args.figures)
    for phase in ("phase2", "phase3", "phase4"):
        folder = getattr(args, phase)
        if folder is None:
            continue
        tables = {p.stem: pd.read_parquet(p) for p in folder.glob("*.parquet")}
        if not tables:
            raise ValueError(f"No research tables found in {folder}")
        args.tables.mkdir(parents=True, exist_ok=True)
        for name in (
            "evaluation",
            "statistical_tests",
            "summary",
            "economic_tests",
            "regime_economics",
            "ablations",
            "sensitivity",
        ):
            if name in tables:
                tables[name].to_csv(args.tables / f"{phase}_{name}.csv", index=False)
        if phase == "phase2":
            from electricity_moe.visualization.phase2 import save_figures as phase2_figures

            folder_out = args.figures / "phase2"
            folder_out.mkdir(parents=True, exist_ok=True)
            phase2_figures(tables, folder_out)
            corr = tables.get("residual_correlation", pd.DataFrame())
            if not corr.empty:
                long = corr.melt(id_vars="model", var_name="other", value_name="correlation")
                heatmap(
                    args.figures,
                    long,
                    "forecast_error_correlation",
                    "model",
                    "other",
                    "correlation",
                )
        elif phase == "phase4":
            economic_figures(args.figures, tables)
        else:
            from electricity_moe.visualization.adaptive import save_figures

            for col in ("soft_expert_weights", "ewma_expert_errors"):
                tables["decisions"][col] = tables["decisions"][col].map(
                    lambda value: json.loads(value) if isinstance(value, str) else value
                )
            args.figures.mkdir(parents=True, exist_ok=True)
            save_figures(tables, args.figures / "phase3")


if __name__ == "__main__":
    main()
