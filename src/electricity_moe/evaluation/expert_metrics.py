"""Chronological validation metrics, dependence-aware intervals, and hindsight oracle."""

from __future__ import annotations

import numpy as np
import pandas as pd

from electricity_moe.features.expert_inputs import ISSUE
from electricity_moe.models.sample_weighting import EXPERT_NAMES

ACTUAL = "actual_price"
EXPERT_PREDICTIONS = tuple(f"{name}_prediction" for name in EXPERT_NAMES)


def oracle(frame: pd.DataFrame) -> pd.DataFrame:
    valid = frame.dropna(subset=[ACTUAL, *EXPERT_PREDICTIONS]).copy()
    errors = valid.loc[:, list(EXPERT_PREDICTIONS)].sub(valid[ACTUAL], axis=0).abs()
    values = valid.loc[:, list(EXPERT_PREDICTIONS)].to_numpy()
    winner = errors.to_numpy().argmin(axis=1)
    valid["oracle_expert"] = np.asarray(EXPERT_NAMES)[winner]
    valid["oracle_prediction"] = values[np.arange(len(values)), winner]
    return valid


def _daily_ci(data: pd.DataFrame, loss: np.ndarray, seed: int, draws: int) -> tuple[float, float]:
    # Resample whole UTC days to retain intraday dependence and regime selection.
    daily = pd.DataFrame({"day": data[ISSUE].dt.floor("D"), "loss": loss})
    totals = daily.groupby("day")["loss"].agg(["sum", "count"]).to_numpy()
    if len(totals) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    boot = np.empty(draws)
    for i in range(draws):
        sums = totals[rng.integers(len(totals), size=len(totals))].sum(axis=0)
        boot[i] = sums[0] / sums[1]
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return float(lo), float(hi)


def metrics(data: pd.DataFrame, column: str, *, seed: int = 0, draws: int = 300) -> dict:
    eligible = data.dropna(subset=[ACTUAL])
    pairs = eligible.dropna(subset=[column])
    y, p = pairs[ACTUAL], pairs[column]
    error = (p - y).to_numpy()
    ref = pairs["persistence_prediction"]
    directional = ref.notna()
    correct = np.sign(y[directional] - ref[directional]) == np.sign(
        p[directional] - ref[directional]
    )
    tp, fp, fn = (
        int(((y < 0) & (p < 0)).sum()),
        int(((y >= 0) & (p < 0)).sum()),
        int(((y < 0) & (p >= 0)).sum()),
    )
    extreme = (y < pairs["extreme_low"]) | (y > pairs["extreme_high"])
    ex = error[extreme]
    lo, hi = _daily_ci(pairs, np.abs(error), seed, draws)
    if "best_static_prediction" in pairs:
        static = pairs["best_static_prediction"]
        shared = static.notna().to_numpy()
        difference = np.abs(error[shared]) - (static[shared] - y[shared]).abs().to_numpy()
        delta_lo, delta_hi = _daily_ci(pairs.loc[shared], difference, seed, draws)
    else:
        difference = np.array([])
        delta_lo = delta_hi = np.nan
    return {
        "n": len(pairs),
        "eligible_n": len(eligible),
        "coverage": len(pairs) / len(eligible) if len(eligible) else np.nan,
        "days": pairs[ISSUE].dt.floor("D").nunique(),
        "mae": float(np.abs(error).mean()) if len(error) else np.nan,
        "mae_low": lo,
        "mae_high": hi,
        "delta_vs_static_mae": float(difference.mean()) if len(difference) else np.nan,
        "delta_vs_static_low": delta_lo,
        "delta_vs_static_high": delta_hi,
        "rmse": float(np.sqrt((error**2).mean())) if len(error) else np.nan,
        "median_ae": float(np.median(np.abs(error))) if len(error) else np.nan,
        "bias": float(error.mean()) if len(error) else np.nan,
        "directional_n": int(directional.sum()),
        "directional_accuracy": float(correct.mean()),
        "negative_n": tp + fn,
        "negative_predicted_n": tp + fp,
        "negative_precision": tp / (tp + fp) if tp + fp else np.nan,
        "negative_recall": tp / (tp + fn) if tp + fn else np.nan,
        "negative_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
        "extreme_n": len(ex),
        "extreme_mae": float(np.abs(ex).mean()) if len(ex) else np.nan,
        "extreme_rmse": float(np.sqrt((ex**2).mean())) if len(ex) else np.nan,
    }


def slices(data: pd.DataFrame, relevance_cutoff: float):
    yield "overall", data
    for method in ("quantile", "rule", "ramp"):
        for expert in EXPERT_NAMES:
            column = f"{expert}_relevance" if method == "quantile" else f"{method}_{expert}"
            yield f"{method}:{expert}", data.loc[data[column] >= relevance_cutoff]
    yield "high_residual_load", data.loc[data["high_residual_load"]]
    local = data["delivery_start"].dt.tz_convert("Europe/Berlin")
    season = local.dt.month.map(
        {
            12: "winter",
            1: "winter",
            2: "winter",
            3: "spring",
            4: "spring",
            5: "spring",
            6: "summer",
            7: "summer",
            8: "summer",
            9: "autumn",
            10: "autumn",
            11: "autumn",
        }
    )
    for name, group in data.groupby(season):
        yield f"season:{name}", group
    for hour, group in data.groupby(local.dt.hour):
        yield f"hour:{hour:02}", group


def evaluate(data: pd.DataFrame, models: list[str], cutoff: float, seed: int, draws: int):
    # Paired panel complements model-specific coverage so thin baselines cannot win on selection.
    records = []
    for name, group in slices(data, cutoff):
        for panel, subset in (("available", group), ("paired", group.dropna(subset=models))):
            records.extend(
                {
                    "slice": name,
                    "panel": panel,
                    "model": model,
                    **metrics(subset, model, seed=seed, draws=draws),
                }
                for model in models
            )
    return pd.DataFrame(records)


def diversity(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    forecasts = data.loc[:, list(EXPERT_PREDICTIONS)]
    residuals = forecasts.sub(data[ACTUAL], axis=0)
    wins = []
    for left in EXPERT_PREDICTIONS:
        for right in EXPERT_PREDICTIONS:
            pair = residuals[[left]].join(residuals[[right]].rename(columns={right: "other"}))
            pair = pair.dropna().abs()
            wins.append(
                {
                    "expert": left,
                    "against": right,
                    "n": len(pair),
                    "win_share": (pair[left] < pair["other"]).mean(),
                }
            )
    return forecasts.corr(), residuals.corr(), pd.DataFrame(wins)
