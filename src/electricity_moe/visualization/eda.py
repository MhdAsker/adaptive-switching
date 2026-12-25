"""Publication-oriented EDA guarded against synthetic/proxy targets."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from electricity_moe.data.errors import DataContractError, LicensedDataRequiredError


def generate_real_intraday_eda(frame: pd.DataFrame, output_dir: Path) -> list[Path]:
    required = {"target_price_eur_mwh", "delivery_start", "data_kind", "source_name"}
    missing = required - set(frame.columns)
    if missing:
        raise DataContractError(f"EDA dataset missing provenance/target columns: {sorted(missing)}")
    if frame.empty:
        raise LicensedDataRequiredError("real intraday dataset is empty")
    if frame["data_kind"].isin({"synthetic_test", "day_ahead", "proxy"}).any():
        raise LicensedDataRequiredError("synthetic, day-ahead, or proxy prices cannot drive EDA")

    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper")
    paths: list[Path] = []

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(frame, x="target_price_eur_mwh", bins=80, ax=ax)
    ax.set(xlabel="Continuous intraday target (EUR/MWh)", ylabel="Observations")
    path = output_dir / "intraday_price_distribution.png"
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    paths.append(path)

    delivery = pd.to_datetime(frame["delivery_start"], utc=True).dt.tz_convert("Europe/Berlin")
    negative = frame.assign(month=delivery.dt.to_period("M").astype(str)).groupby("month")[
        "target_price_eur_mwh"
    ].apply(lambda values: (values < 0).mean())
    fig, ax = plt.subplots(figsize=(8, 4))
    negative.plot(ax=ax)
    ax.set(xlabel="Delivery month (Europe/Berlin)", ylabel="Negative-price frequency")
    path = output_dir / "negative_price_frequency.png"
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    paths.append(path)
    return paths

