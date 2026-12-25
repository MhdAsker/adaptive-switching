"""Local diagnostics and publication-safe Phase 7 aggregate exports."""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from electricity_moe.backtesting.idaep import LABEL, RELEASE
from electricity_moe.backtesting.phase7 import (
    ReleasedHistory,
    _features,
    _fixed,
    _rank_regime,
    _write,
    bias_path,
)
from electricity_moe.evaluation.statistical_tests import (
    block_intervals,
    diebold_mariano,
    holm,
    paired_days,
)
from electricity_moe.features.expert_inputs import DA_PRICE, ID_PRICE, ISSUE
from electricity_moe.models.sample_weighting import EXPERT_NAMES

matplotlib.use("Agg")
from matplotlib import pyplot as plt

NAMES = {
    "M01": "Phase 6 pooled XGBoost",
    "M02": "Phase 6 combined soft",
    "M03": "Phase 6 ridge",
    "M04": "Eligible day-ahead price",
    "M05": "Pooled spread XGBoost",
    "M06": "Validation-selected spread specialist",
    "M07": "Static spread ensemble",
    "M08": "Adaptive spread ensemble",
    "M09": "Validation-selected bias policy",
    "M10": "Adaptive seven-expert mixture",
    "M11": "Validation-selected refit schedule",
    "M12": "Validation-selected architecture",
    "A_ridge": "Anchored ridge",
    "P7_direct": "Phase 7 direct-price XGBoost",
    "P7_hard": "Hard spread selection",
    "Shrink": "Causal spread shrinkage",
    "Direct_bias": "Direct XGBoost + rolling median bias",
    "Retrained_fixed_weights": "Refitted experts with fixed weights",
    "Retrained_adaptive": "Refitted experts with adaptive weights",
    "Weather_market": "Market-only, matched-history fit",
    "Weather_daily": "Daily-run weather, matched-history fit",
    "Weather_daily_extended": "Daily-run weather + directional and ramp features",
    "R_expanding": "Monthly expanding-window refit",
    "R_week_180": "Weekly 180-day refit",
    "R_week_365": "Weekly 365-day refit",
    **{f"R_month_{n}": f"Monthly {n}-day refit" for n in (90, 180, 365, 730)},
    **{f"M06_{x}": f"{x.title()} spread expert" for x in EXPERT_NAMES},
    **{f"No_{x}": f"Pooled spread without {x} family" for x in EXPERT_NAMES[:-1]},
    **{f"P6_{x}_prediction": f"Phase 6 {x} expert" for x in EXPERT_NAMES},
    **{f"P6_B{i:02}": f"Phase 6 B{i:02}" for i in range(1, 17)},
    "P6_hedge": "Phase 6 delayed Hedge",
}
PRIMARY = [f"M{i:02}" for i in range(1, 13)]
PLOT_MODELS = ("M01", "M02", "M03", "M04", "M05", "M08", "M10", "M12")
REGIMES = ("Wind proxy", "Solar proxy", "Temperature scarcity proxy", "Auction movement", "Mixed")
VINTAGE = (
    DA_PRICE,
    ID_PRICE,
    "wind_speed_ms",
    "temperature_c",
    "shortwave_radiation_wm2",
    "cloud_cover_pct",
    "auction_range",
)


def _metric(frame, model, eligible):
    p = frame[model]
    valid = frame[LABEL].notna() & p.notna()
    truth, forecast = frame.loc[valid, LABEL], p[valid]
    error = forecast - truth
    tails = valid & (frame[LABEL].lt(frame["extreme_low"]) | frame[LABEL].gt(frame["extreme_high"]))
    e_tail = p[tails] - frame.loc[tails, LABEL]
    reference = frame.loc[valid, ID_PRICE]
    comparable = reference.notna()
    tp = int(((forecast < 0) & (truth < 0)).sum())
    fp = int(((forecast < 0) & (truth >= 0)).sum())
    fn = int(((forecast >= 0) & (truth < 0)).sum())
    return {
        "predictions": int(valid.sum()),
        "eligible": eligible,
        "coverage": float(valid.sum() / max(1, eligible)),
        "mae": error.abs().mean(),
        "rmse": np.sqrt((error**2).mean()),
        "median_ae": error.abs().median(),
        "bias": error.mean(),
        "directional_accuracy": (
            np.sign(forecast[comparable] - reference[comparable])
            == np.sign(truth[comparable] - reference[comparable])
        ).mean(),
        "negative_precision": tp / (tp + fp) if tp + fp else np.nan,
        "negative_recall": tp / (tp + fn) if tp + fn else np.nan,
        "negative_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
        "extreme_n": int(tails.sum()),
        "extreme_mae": e_tail.abs().mean(),
        "extreme_rmse": np.sqrt((e_tail**2).mean()),
        "spearman": truth.corr(forecast, method="spearman"),
        "kendall": truth.corr(forecast, method="kendall"),
    }


def _paired(frame, strategies, reference, draws, seed):
    rows = []
    for model in strategies:
        matched = frame.dropna(subset=[LABEL, model, reference])
        dates = paired_days(matched, model, reference)
        err = matched[model] - matched[LABEL]
        base = matched[reference] - matched[LABEL]
        skill = 1 - err.abs().sum() / base.abs().sum() if base.abs().sum() else np.nan
        rows.append(
            {
                "strategy": model,
                "model": NAMES[model],
                "baseline": reference,
                "skill": skill,
                "model_mae_matched": err.abs().mean(),
                "baseline_mae_matched": base.abs().mean(),
                "bias_difference": err.mean() - base.mean(),
                **diebold_mariano(dates),
                **block_intervals(dates, 3, draws, seed),
            }
        )
    out = pd.DataFrame(rows)
    out["holm_p"] = holm(out["p_value"].tolist())
    return out


def _scores(frame, strategies, paired, draws, seed):
    rows = []
    for mode, window in [
        ("Available observations", frame),
        ("Same products as SDAC", frame.dropna(subset=[LABEL, "M04", *PRIMARY])),
    ]:
        baseline = paired.set_index("strategy")
        for model in strategies:
            row = _metric(window, model, len(window))
            own = block_intervals(paired_days(window, model, LABEL), 3, draws, seed)
            paired_row = baseline.loc[model]
            rows.append(
                {
                    "sample": mode,
                    "strategy": model,
                    "model": NAMES[model],
                    **row,
                    "mae_ci_low": own["mae_low"],
                    "mae_ci_high": own["mae_high"],
                    "skill_vs_da": paired_row["skill"],
                    "paired_n": paired_row["paired_n"],
                }
            )
    return pd.DataFrame(rows)


def _distribution(frame, col):
    s = frame[col].dropna()
    q = s.quantile([0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {
        "n": len(s),
        "mean": s.mean(),
        "p05": q.loc[0.05],
        "p25": q.loc[0.25],
        "median": q.loc[0.5],
        "p75": q.loc[0.75],
        "p95": q.loc[0.95],
        "p99": q.loc[0.99],
        "negative_share": s.lt(0).mean(),
    }


def _temporal(panel, data, strategies):
    sample = panel.dropna(subset=[LABEL, "M04", *PRIMARY]).copy()
    monthly, rolling, dist = [], [], []
    panel_month = panel[ISSUE].dt.strftime("%Y-%m")
    for month, window in panel.groupby(panel_month):
        on_common = sample.loc[sample[ISSUE].dt.strftime("%Y-%m").eq(month)]
        for model in strategies:
            monthly.append(
                {
                    "month": month,
                    "strategy": model,
                    "model": NAMES[model],
                    **_metric(on_common, model, len(on_common)),
                }
            )
        for name in (LABEL, *strategies):
            dist.append({"month": month, "series": name, **_distribution(window, name)})
    for model in PLOT_MODELS:
        view = sample.dropna(subset=[model]).copy()
        view["date"] = view[ISSUE].dt.floor("D")
        error = view[model] - view[LABEL]
        daily = (
            view.assign(ae=error.abs(), se=error**2, bias=error)
            .groupby("date")
            .agg(
                n=(LABEL, "size"),
                ae=("ae", "sum"),
                se=("se", "sum"),
                bias=("bias", "sum"),
                price=(LABEL, "sum"),
            )
        )
        summed = daily.rolling("14D").sum()
        # 14-day median over products, rather than a median of daily medians.
        index = pd.DatetimeIndex(view[ISSUE])
        m = pd.Series(view[LABEL].to_numpy(), index=index).rolling("14D").median()
        daily_median = m.groupby(index.floor("D")).last()
        roll = pd.DataFrame(
            {
                "date": daily.index.strftime("%Y-%m-%d"),
                "strategy": model,
                "model": NAMES[model],
                "mae": (summed.ae / summed.n).to_numpy(),
                "rmse": np.sqrt(summed.se / summed.n).to_numpy(),
                "price_mean": (summed.price / summed.n).to_numpy(),
                "price_median": daily_median.reindex(daily.index).to_numpy(),
                "bias": (summed.bias / summed.n).to_numpy(),
                "n": summed.n.to_numpy(),
            }
        )
        rolling.append(roll)
    annual = []
    for year, window in data.groupby(data["delivery_start"].dt.tz_convert("Europe/Berlin").dt.year):
        annual.append({"year": year, **_distribution(window, LABEL)})
    threshold = data.loc[data[RELEASE].lt(pd.Timestamp("2026-01-01T00:00Z")), LABEL].quantile(0.99)
    for record in dist:
        if record["series"] == LABEL:
            y = panel.loc[panel_month.eq(record["month"]), LABEL]
            record["spike_share"] = y.gt(threshold).mean()
            record["spike_threshold"] = threshold
    return (
        pd.DataFrame(monthly),
        pd.concat(rolling, ignore_index=True),
        pd.DataFrame(dist),
        pd.DataFrame(annual),
    )


def _covariate_shift(train, test, models, data):
    before = train[LABEL].dropna()
    lo, hi = before.quantile([0.01, 0.99])
    price_bins = pd.cut(
        test[LABEL],
        [-np.inf, lo, before.quantile(0.50), hi, np.inf],
        labels=[
            "Below development p01",
            "Development p01-p50",
            "Development p50-p99",
            "Above development p99",
        ],
    )
    tails, cause, calibration, residual = [], [], [], []
    X = _features(data, "weather")
    reference_mask = (
        data[ISSUE].lt(pd.Timestamp("2026-01-01T00:00Z"))
        & data[RELEASE].lt(pd.Timestamp("2026-01-01T00:00Z"))
        & data[ISSUE].ge(pd.Timestamp("2024-04-04T00:00Z"))
    )
    reference = X.loc[reference_mask]
    indexed = X.assign(forecast_id=data["forecast_id"]).set_index("forecast_id")
    challenge = indexed.loc[test["forecast_id"]].set_axis(test.index)
    extreme = pd.Series(False, index=test.index)
    for name in VINTAGE:
        baseline = reference[name].dropna()
        recent = challenge[name].dropna()
        if baseline.empty or recent.empty:
            continue
        low, high = baseline.quantile([0.01, 0.99])
        outlier = challenge[name].notna() & ~challenge[name].between(low, high)
        extreme |= outlier
        cause.append(
            {
                "feature": name,
                "development_median": baseline.median(),
                "test_median": recent.median(),
                "development_p01": low,
                "development_p99": high,
                "outside_p01_p99_share": outlier.sum() / len(recent),
                "outside_min_max_share": (~recent.between(baseline.min(), baseline.max())).mean(),
                "test_missing_share": challenge[name].isna().mean(),
                "ks_distance": ks_2samp(baseline, recent).statistic,
            }
        )
    for model in models:
        local = test.dropna(subset=[model, LABEL])
        diffs = local[model] - local[LABEL]
        for scale, eligible in [
            ("Any covariate outside p01-p99", extreme),
            ("All observed covariates within p01-p99", ~extreme),
            *((str(group), price_bins.eq(group)) for group in price_bins.cat.categories),
            ("January-July", test[ISSUE].dt.month.le(7)),
            ("August-December", test[ISSUE].dt.month.ge(8)),
        ]:
            view = local.loc[eligible.reindex(local.index)]
            if not view.empty:
                tails.append(
                    {
                        "strategy": model,
                        "model": NAMES[model],
                        "condition": scale,
                        **_metric(view, model, len(view)),
                        "actual_mean": view[LABEL].mean(),
                        "forecast_mean": view[model].mean(),
                    }
                )
        for half, group in local.groupby(
            np.where(local[ISSUE].dt.month.le(7), "Jan-Jul", "Aug-Dec")
        ):
            for band, cell in group.groupby(
                pd.qcut(group[model], 10, duplicates="drop"), observed=True
            ):
                if len(cell) >= 30:
                    calibration.append(
                        {
                            "strategy": model,
                            "model": NAMES[model],
                            "period": half,
                            "n": len(cell),
                            "band": str(band),
                            "forecast_mean": cell[model].mean(),
                            "actual_mean": cell[LABEL].mean(),
                        }
                    )
        edges = [
            -np.inf,
            -400,
            -200,
            -100,
            -60,
            -35,
            -20,
            -10,
            0,
            10,
            20,
            35,
            60,
            100,
            200,
            400,
            np.inf,
        ]
        counts = pd.cut(diffs, edges).value_counts(sort=False)
        for interval, count in counts.items():
            residual.append(
                {
                    "strategy": model,
                    "model": NAMES[model],
                    "band": str(interval),
                    "count": int(count),
                    "share": count / len(diffs),
                }
            )
    return map(pd.DataFrame, (tails, cause, calibration, residual))


def _specialization(reference, p6, panel):
    names = [f"{expert}_prediction" for expert in EXPERT_NAMES]
    originals = p6[names]
    errors = originals.sub(p6[LABEL], axis=0)
    distance = errors.abs()
    audit = pd.read_parquet(
        reference / "final/forecasts.parquet",
        columns=["forecast_id", "strategy_id", "selected_expert"],
        filters=[("strategy_id", "==", "B12")],
    )
    selected = p6[["forecast_id"]].merge(audit, on="forecast_id", how="left")["selected_expert"]
    chosen_loss = np.array(
        [
            distance.iloc[i][f"{name}_prediction"] if name in EXPERT_NAMES else np.nan
            for i, name in enumerate(selected)
        ]
    )
    min_loss = distance.min(axis=1).to_numpy()
    outcome = pd.DataFrame(
        {
            "forecast_id": p6["forecast_id"],
            "at": p6[RELEASE],
            "issuance": p6[ISSUE],
            "chosen": selected,
            "oracle": distance.idxmin(axis=1).str.replace("_prediction", ""),
            "chosen_abs_error": chosen_loss,
            "oracle_abs_error": min_loss,
            "missed_improvement": chosen_loss - min_loss,
            "is_optimal": np.isclose(chosen_loss, min_loss),
        }
    )
    correlations = []
    for metric, matrix in [("Forecast", originals), ("Signed residual", errors)]:
        values = matrix.corr()
        for a in names:
            for b in names:
                correlations.append(
                    {
                        "metric": metric,
                        "expert_a": a.removesuffix("_prediction"),
                        "expert_b": b.removesuffix("_prediction"),
                        "correlation": values.loc[a, b],
                    }
                )
    phase7_candidates = [f"M06_{expert}" for expert in EXPERT_NAMES]
    seven = panel[phase7_candidates].sub(panel[LABEL], axis=0)
    summary = {
        "phase6_hard_oracle_hit_rate": outcome["is_optimal"].mean(),
        "phase6_hard_mae": float(np.nanmean(chosen_loss)),
        "phase6_five_oracle_mae": float(np.nanmean(min_loss)),
        "phase6_missed_mae": float(np.nanmean(chosen_loss - min_loss)),
        "phase6_mean_disagreement": originals.std(axis=1).mean(),
        "phase7_five_oracle_mae": seven.abs().min(axis=1).mean(),
        "phase7_five_oracle_n": int(seven.notna().all(axis=1).sum()),
    }
    return pd.DataFrame(correlations), outcome, summary


def _bias_sensitivity(output, panel, features_data, cfg, selected):
    """Choose one horizon per correction on 2025 and replay every method once."""
    data = features_data.copy()
    first = pd.Timestamp(cfg["fit_start"])
    cutoff = pd.Timestamp(cfg["initial_cutoff"])
    train_end = pd.Timestamp(cfg["test_start"])
    fit_view = _features(data, "weather")
    saved_dev = output / "predictions_2025.parquet"
    columns = [f"M06_{name}" for name in EXPERT_NAMES]
    if saved_dev.is_file():
        dev = pd.read_parquet(saved_dev)
    else:
        # Older local runs persisted the frozen recipe and holdout first.
        eligible = data[ISSUE].between(cutoff, train_end, inclusive="left")
        fit_view["previous_auction_price"] = data["previous_auction_price"]
        from electricity_moe.backtesting.phase7 import WEATHER_EXTRA

        for field in WEATHER_EXTRA:
            fit_view[field] = np.nan
        candidates, _, _ = _fixed(
            data,
            {"sparse": fit_view},
            first,
            cutoff,
            eligible,
            cfg,
            compare_features=False,
        )
        dev = data.loc[eligible, ["forecast_id", ISSUE, RELEASE, LABEL, DA_PRICE]].join(candidates)
        dev["M04"] = dev[DA_PRICE]
        dev.to_parquet(saved_dev, index=False)
    base = pd.concat([dev, panel], ignore_index=True)
    regime_lookup = pd.Series(_rank_regime(fit_view), index=data["forecast_id"])
    regimes = base["forecast_id"].map(regime_lookup).to_numpy()
    history = ReleasedHistory.build(base)
    actual, auction = base[LABEL].to_numpy(), base["M04"].to_numpy()
    forecasts = base[columns].to_numpy()
    raw = forecasts @ np.asarray(selected["static_weights"])
    tail = len(panel)
    matrix = panel.copy()
    validation = pd.read_parquet(output / "validation.parquet")
    winner = validation.loc[validation.selection.eq("bias")]
    rows = []
    for method in ("none", "mean", "median", "ewma", "regime", "anchored"):
        if method == "none":
            chosen, days, estimate = "M07", None, raw
        else:
            chosen = str(
                winner.loc[winner.candidate.str.startswith(f"bias_{method}_"), "candidate"].iloc[0]
            )
            days = int(chosen.split("_")[-1])
            x = auction[:, None] if method == "anchored" else forecasts
            adjustment = bias_path(
                history, x, actual, regimes, "ewma" if method == "anchored" else method, days
            )
            estimate = (
                auction + adjustment[:, 0]
                if method == "anchored"
                else (forecasts + adjustment) @ np.asarray(selected["static_weights"])
            )
        matrix["sensitivity"] = estimate[-tail:]
        stats = _metric(matrix, "sensitivity", tail)
        rows.append(
            {
                "method": method,
                "window_days": days,
                "validation_mae": winner.loc[winner.candidate.eq(chosen), "mae"].iloc[0],
                **stats,
            }
        )
    return pd.DataFrame(rows)


def _plots(path, month, distributions, calibration, before):
    root = path / "figures"
    root.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#223548",
            "axes.titleweight": "bold",
            "svg.fonttype": "none",
        }
    )
    palette = {"M04": "#0b756f", "M02": "#a65e33", "M05": "#575ba8", "M10": "#23618f"}

    def save(fig, name):
        fig.tight_layout(pad=2)
        destination = root / f"{name}.svg"
        fig.savefig(destination, bbox_inches="tight")
        plt.close(fig)
        lines = destination.read_text(encoding="utf-8").splitlines()
        destination.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 4))
    for key in palette:
        block = month.loc[month.strategy.eq(key)]
        ax.plot(
            block["month"].str[-2:],
            block.mae,
            marker="o",
            markersize=4,
            color=palette[key],
            label=NAMES[key],
        )
    ax.set(
        xlabel="2026 UTC issuance month",
        ylabel="MAE (EUR/MWh)",
        title="ID-AEP forecasting error on the common SDAC sample",
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    save(fig, "monthly-mae")

    fig, ax = plt.subplots(figsize=(8, 4))
    y = distributions.loc[distributions.series.eq(LABEL)]
    x = y["month"].str[-2:]
    ax.fill_between(x, y.p05, y.p95, color="#dbe9f5", label="Observed P05-P95")
    ax.plot(x, y["median"], color="#183e58", marker="o", markersize=4, label="Observed median")
    old = distributions.loc[distributions.series.eq("M02")]
    ax.plot(x, old["median"], color=palette["M02"], linestyle="--", label="Phase 6 mixture median")
    ax.set(
        xlabel="2026 UTC issuance month",
        ylabel="EUR/MWh",
        title="The upper tail widened as Phase 6 forecasts lagged",
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, fontsize=8)
    save(fig, "price-distribution")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, sharex=True)
    for ax, period in zip(axes, ["Jan-Jul", "Aug-Dec"], strict=True):
        q = calibration.loc[calibration.period.eq(period)]
        for key in ("M02", "M04", "M05"):
            part = q.loc[q.strategy.eq(key)]
            ax.plot(
                part.forecast_mean,
                part.actual_mean,
                marker="o",
                markersize=4,
                label=NAMES[key],
                color=palette[key],
            )
        boundary = float(max(q.actual_mean.max(), q.forecast_mean.max()))
        ax.plot([0, boundary], [0, boundary], color="#bbc5d2", linestyle="--")
        ax.set(title=period, xlabel="Mean forecast within bin (EUR/MWh)")
    axes[0].set_ylabel("Mean observed price (EUR/MWh)")
    axes[1].legend(frameon=False, fontsize=7)
    save(fig, "price-calibration")

    fig, ax = plt.subplots(figsize=(8, 4))
    b = (
        before.loc[before.strategy.isin(PRIMARY)]
        .dropna(subset=["mae_diff"])
        .sort_values("mae_diff")
    )
    ax.errorbar(
        b["mae_diff"],
        np.arange(len(b)),
        xerr=np.maximum(0, [b["mae_diff"] - b["mae_low"], b["mae_high"] - b["mae_diff"]]),
        fmt="o",
        color="#23618f",
        capsize=3,
    )
    ax.axvline(0, color="#788697", linestyle="--")
    ax.set(
        yticks=np.arange(len(b)),
        yticklabels=b["strategy"],
        xlabel="Paired MAE difference (EUR/MWh)",
        title="Exploratory comparison against Phase 6 soft adaptation",
    )
    save(fig, "phase6-comparison")


def report(reference: Path, output: Path, public: Path):
    panel = pd.read_parquet(output / "predictions_2026.parquet")
    cfg = json.loads((output / "frozen.json").read_text(encoding="utf-8"))["configuration"]
    protocols = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
    p6 = pd.read_parquet(reference / "final/scored.parquet").sort_values(ISSUE, ignore_index=True)
    data = pd.read_parquet(reference / "phase6-idaep/snapshots.parquet")
    train = data.loc[data[RELEASE].lt(pd.Timestamp(cfg["test_start"]))]
    strategies = [c for c in NAMES if c in panel and panel[c].notna().any()]
    da = _paired(panel, strategies, "M04", cfg["bootstrap_draws"], cfg["seed"])
    before = _paired(panel, strategies, "M02", cfg["bootstrap_draws"], cfg["seed"])
    common = panel.dropna(subset=[LABEL, "M04", *PRIMARY])
    scoreboard = _scores(panel, strategies, da, cfg["bootstrap_draws"], cfg["seed"])
    monthly, rolling, distributions, annual = _temporal(
        panel, data.loc[data[RELEASE].le(pd.Timestamp(cfg["observations_as_of"]))], strategies
    )
    tails, features, calibration, residuals = _covariate_shift(train, panel, PLOT_MODELS, data)
    correlations, selection, specialization = _specialization(reference, p6, panel)
    groups = []
    for code, regime in enumerate(REGIMES):
        block = common.loc[common["regime_code"].eq(code)]
        for name in PRIMARY:
            groups.append(
                {
                    "regime": regime,
                    "strategy": name,
                    "model": NAMES[name],
                    **_metric(block, name, len(block)),
                }
            )
    weather_rows = []
    for key in ("daily_age_h", "sparse_age_h", "daily_lead_h"):
        if key in panel:
            eligible = panel[key].dropna()
            weather_rows.append(
                {
                    "clock": key,
                    "n": len(eligible),
                    "median": eligible.median(),
                    "p95": eligible.quantile(0.95),
                }
            )
    clocks = {
        "sparse_age_h": (0, 24, 48, 72, np.inf),
        "daily_age_h": (0, 12, 18, 24, 30, np.inf),
        "daily_lead_h": (0, 12, 18, 24, 30, np.inf),
    }
    for clock, edges in clocks.items():
        if clock not in common:
            continue
        for start, end in pairwise(edges):
            slot = common.loc[common[clock].between(start, end, inclusive="left")]
            if slot.empty:
                continue
            for key in ("M02", "M05", "Weather_daily", "Weather_daily_extended", "Weather_market"):
                if key in slot:
                    weather_rows.append(
                        {
                            "clock": clock + "_band",
                            "lower_hours": start,
                            "upper_hours": end if np.isfinite(end) else None,
                            "strategy": key,
                            "n": int(slot[key].notna().sum()),
                            "mae": (slot[key] - slot[LABEL]).abs().mean(),
                        }
                    )
    performance = (
        pd.read_parquet(output / "fit_log.parquet")
        .groupby("model", as_index=False)
        .agg(
            model_fits=("n", "size"),
            total_cpu_wall_seconds=("seconds", "sum"),
        )
    )
    biases = _bias_sensitivity(output, panel, data, cfg, protocols["selected"])
    choice_audit = pd.read_parquet(output / "decision_audit.parquet", columns=[ISSUE, "shrinkage"])
    match_ids = panel["M04"].notna().to_numpy()
    fractions = choice_audit.loc[match_ids, "shrinkage"].value_counts().rename_axis("fraction")
    fractions = fractions.rename("n").reset_index().assign(share=lambda x: x.n / x.n.sum())
    shap = pd.read_parquet(output / "shap.parquet")
    shap_groups = shap.groupby(["strategy", "group"], as_index=False).agg(
        sum_mean_abs_shap=("mean_abs_shap", "sum"), features=("feature", "size"), n=("n", "min")
    )
    saved = {
        "leaderboard": scoreboard,
        "matched_dayahead": da,
        "before_after": before,
        "monthly": monthly,
        "rolling": rolling,
        "monthly_distributions": distributions,
        "annual_distributions": annual,
        "condition_errors": tails,
        "feature_shift": features,
        "calibration": calibration,
        "residuals": residuals,
        "expert_correlations": correlations,
        "regime_performance": pd.DataFrame(groups),
        "weather_freshness": pd.DataFrame(weather_rows),
        "computation": performance,
        "shap": shap,
        "shap_groups": shap_groups,
        "validation": pd.read_parquet(output / "validation.parquet"),
        "specialization": pd.DataFrame([specialization]),
        "bias_methods": biases,
        "shrinkage": fractions,
    }
    public.mkdir(exist_ok=True, parents=True)
    for key, frame in saved.items():
        frame.to_csv(public / f"{key}.csv", encoding="utf-8-sig", index=False, float_format="%.8g")
    selection.to_parquet(output / "selection_outcomes.parquet", index=False)
    largest = panel.assign(abs_error=(panel.M02 - panel[LABEL]).abs()).nlargest(25, "abs_error")
    largest[
        [ISSUE, "delivery_start", RELEASE, LABEL, "M01", "M02", "M04", "M12", "abs_error"]
    ].to_parquet(
        output / "largest_errors.parquet",
        index=False,
    )
    _write(
        public / "study.json",
        {
            **protocols,
            "common_products": len(common),
            "target_spike_threshold": float(train[LABEL].quantile(0.99)),
            "limitation": "Exploratory, after inspection of the original 2026 holdout.",
        },
    )
    _plots(public, monthly, distributions, calibration, before)
    print(
        f"Published {len(saved)} aggregate tables and four figures.",
        flush=True,
    )
