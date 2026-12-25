"""Paired forecast comparison on a UTC calendar-day grid."""

import numpy as np
import pandas as pd
from scipy.stats import norm


def paired_days(data: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    paired = data.dropna(subset=["actual_price", a, b])
    if paired.empty:
        return pd.DataFrame(columns=["abs_a", "abs_b", "sq_a", "sq_b", "n"], dtype=float)
    ea = paired[a] - paired["actual_price"]
    eb = paired[b] - paired["actual_price"]
    calendar = "delivery_start" if "delivery_start" in paired else "forecast_issued_at"
    daily = (
        pd.DataFrame(
            {
                "abs_a": ea.abs(),
                "abs_b": eb.abs(),
                "sq_a": ea**2,
                "sq_b": eb**2,
                "n": 1,
                "day": paired[calendar].dt.floor("D"),
            }
        )
        .groupby("day")
        .sum()
    )
    return daily.asfreq("D", fill_value=0)


def diebold_mariano(days: pd.DataFrame, lag: int = 7) -> dict:
    """Bartlett HAC on daily paired loss totals with observation-count centering."""
    n = float(days["n"].sum())
    d = (days["abs_a"] - days["abs_b"]).to_numpy()
    if lag < 0:
        raise ValueError("HAC lag must be nonnegative")
    if n == 0:
        return {"paired_n": 0, "observed_days": 0, "dm": np.nan, "p_value": np.nan}
    mean = float(d.sum() / n)
    centered = d - mean * days["n"].to_numpy()
    count = len(d)
    var_sum = float(centered @ centered)
    for i in range(1, min(lag, count - 1) + 1):
        var_sum += 2 * (1 - i / (lag + 1)) * float(centered[i:] @ centered[:-i])
    observed = int((days["n"] > 0).sum())
    statistic = mean * n / np.sqrt(var_sum) if observed >= 3 and var_sum > 0 else np.nan
    return {
        "paired_n": int(n),
        "observed_days": observed,
        "mae_diff": mean,
        "dm": statistic,
        "p_value": float(2 * norm.sf(abs(statistic))),
    }


def block_intervals(
    days: pd.DataFrame,
    length: int,
    draws: int = 500,
    seed: int = 0,
) -> dict:
    """Circular moving blocks of calendar days retain intra- and interday dependence."""
    keys = ("mae", "rmse", "relative")
    output = {f"{k}_{side}": np.nan for k in keys for side in ("low", "high")}
    if length < 1 or draws < 1:
        raise ValueError("block length and bootstrap draws must be positive")
    if len(days) < 2 * length or (days["n"] > 0).sum() < 3:
        return output
    values = days[["abs_a", "abs_b", "sq_a", "sq_b", "n"]].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(draws):
        starts = rng.integers(len(values), size=int(np.ceil(len(values) / length)))
        indices = ((starts[:, None] + np.arange(length)) % len(values)).ravel()[: len(values)]
        a, b, sa, sb, n = values[indices].sum(axis=0)
        if n:
            samples.append(
                ((a - b) / n, np.sqrt(sa / n) - np.sqrt(sb / n), (b - a) / b if b > 0 else np.nan)
            )
    for i, key in enumerate(keys):
        values_i = [r[i] for r in samples if np.isfinite(r[i])]
        if values_i:
            output[f"{key}_low"], output[f"{key}_high"] = np.quantile(values_i, [0.025, 0.975])
    return output


def holm(p_values: list[float]) -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(values), np.nan)
    indices = sorted(np.flatnonzero(np.isfinite(values)), key=lambda i: values[i])
    if indices:
        multipliers = len(values) - np.arange(len(indices))
        adjusted[indices] = np.minimum(1, np.maximum.accumulate(values[indices] * multipliers))
    return adjusted
