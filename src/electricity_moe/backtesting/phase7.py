"""Phase 7 challengers against the archived Phase 6 experiment."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from electricity_moe.backtesting.idaep import LABEL, RELEASE, _features
from electricity_moe.config import load_yaml
from electricity_moe.data.asof import availability_asof_join
from electricity_moe.data.errors import DataContractError, FutureInformationError
from electricity_moe.data.idaep_snapshots import _read_receipts, verify_snapshots
from electricity_moe.data.phase6_sources import parse_weather
from electricity_moe.features.expert_inputs import DA_PRICE, ID_PRICE, ISSUE
from electricity_moe.models.sample_weighting import EXPERT_NAMES

MISSING = np.nan
SHARED = (
    DA_PRICE,
    ID_PRICE,
    "price_age_minutes",
    "id_da_spread",
    "da_lag_60m",
    "previous_auction_price",
    "local_hour_sin",
    "local_hour_cos",
    "local_weekday",
    "local_month",
    "utc_offset_minutes",
)
SPECIAL = {
    "wind": ("wind_speed_ms", "wind_direction_sin", "wind_direction_cos", "offshore_wind"),
    "solar": (
        "shortwave_radiation_wm2",
        "cloud_cover_pct",
        "irradiance_ramp",
        "solar_elevation_deg",
        "daylight_hours",
    ),
    "scarcity": ("temperature_c", "temperature_anomaly"),
    "momentum": ("auction_range",),
}
POOLED = tuple(dict.fromkeys((*SHARED, *(c for columns in SPECIAL.values() for c in columns))))
WEATHER_EXTRA = (
    "wind_direction_sin",
    "wind_direction_cos",
    "offshore_wind",
    "irradiance_ramp",
    "temperature_anomaly",
)


def _digest(path: Path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def load_reference(reference):
    receipt = json.loads((reference / "reference.json").read_text(encoding="utf-8"))
    for path, digest in receipt["files"].items():
        if _digest(reference / path) != digest:
            raise DataContractError(f"Archived Phase 6 file changed: {path}")
    frozen = json.loads((reference / "final/final_run.json").read_text(encoding="utf-8"))
    data = pd.read_parquet(reference / "phase6-idaep/snapshots.parquet")
    verify_snapshots(data)
    test = pd.read_parquet(reference / "final/scored.parquet").sort_values(ISSUE, ignore_index=True)
    return receipt, frozen, data, test


def features(data, weather_root):
    sparse = _features(data, "weather")
    sparse["previous_auction_price"] = data["previous_auction_price"]
    for field in WEATHER_EXTRA:
        sparse[field] = MISSING
    none = sparse.copy()
    none.loc[:, [c for c in POOLED if c not in SHARED and c != "auction_range"]] = MISSING
    records = list(_read_receipts(weather_root, "ifs_00z-*.json")) if weather_root else []
    frames = [parse_weather(receipt) for receipt in records]
    if not frames:
        return {"market": none, "sparse": sparse}, pd.DataFrame(index=data.index), []
    weather = pd.concat(frames, ignore_index=True)
    weather["wind_direction_sin"] = np.sin(np.deg2rad(weather["wind_direction_100m"]))
    weather["wind_direction_cos"] = np.cos(np.deg2rad(weather["wind_direction_100m"]))
    weather["offshore_wind"] = weather["wind_speed_100m"].where(weather["location"].eq("north_sea"))
    times = ["initialization_time", "valid_hour", "available_at"]
    columns = {
        "wind_speed_100m": "wind_speed_ms",
        "temperature_2m": "temperature_c",
        "shortwave_radiation": "shortwave_radiation_wm2",
        "cloud_cover": "cloud_cover_pct",
        "wind_direction_sin": "wind_direction_sin",
        "wind_direction_cos": "wind_direction_cos",
        "offshore_wind": "offshore_wind",
    }
    vector = weather.groupby(times, as_index=False)[list(columns)].mean().rename(columns=columns)
    vector["irradiance_ramp"] = vector.groupby("initialization_time")[
        "shortwave_radiation_wm2"
    ].diff()
    left = data[[ISSUE, "delivery_start"]].assign(valid_hour=data["delivery_start"].dt.floor("h"))
    eligible = availability_asof_join(left, vector, by=["valid_hour"]).sort_values(ISSUE)
    eligible.index = data.index
    initialized = eligible["initialization_time"]
    if (initialized + pd.Timedelta(hours=8) > eligible[ISSUE]).any():
        raise FutureInformationError("daily weather was used before its dissemination boundary")
    daily = sparse.copy()
    enriched = [*columns.values(), "irradiance_ramp"]
    daily[enriched] = eligible[enriched]
    daily["temperature_anomaly"] = daily["temperature_c"] - (
        daily["temperature_c"].shift().rolling(14 * 96, min_periods=96).mean()
    )
    clocks = pd.DataFrame(
        {
            "daily_age_h": (data[ISSUE] - initialized).dt.total_seconds() / 3600,
            "daily_lead_h": (data["delivery_start"] - initialized).dt.total_seconds() / 3600,
            "sparse_age_h": (data[ISSUE] - data["weather_initialized_at"]).dt.total_seconds()
            / 3600,
        }
    )
    basic = daily.copy()
    basic.loc[:, list(WEATHER_EXTRA)] = MISSING
    return (
        {"market": none, "sparse": sparse, "daily": basic, "daily_extended": daily},
        clocks,
        [r.content_sha256 for r in records],
    )


def _rank_regime(X):
    """Issue-known conditions for grouping bias and diagnostics."""
    flags = np.stack(
        [
            X["wind_speed_ms"].fillna(0).to_numpy() / 10,
            X["shortwave_radiation_wm2"].fillna(0).to_numpy() / 450,
            (12 - X["temperature_c"]).clip(lower=0).fillna(0).to_numpy() / 16,
            X["auction_range"].fillna(0).to_numpy() / 45,
        ],
        axis=1,
    )
    return np.where(flags.max(axis=1) < 0.45, 4, flags.argmax(axis=1))


def fit_mask(data, issue, first, days, *, anchored):
    beginning = max(first, issue - pd.Timedelta(days=days)) if days is not None else first
    mask = (
        data[ISSUE].ge(beginning)
        & data[ISSUE].lt(issue)
        & data[RELEASE].lt(issue)
        & data[LABEL].notna()
    )
    return mask & data[DA_PRICE].notna() if anchored else mask


def _fit_predict(
    data,
    X,
    rows,
    at,
    first,
    config,
    *,
    days=None,
    model="tree",
    group="pooled",
    anchored=True,
    ablate=None,
):
    start = perf_counter()
    columns = (
        [c for c in (*SHARED, *SPECIAL[group]) if c in X] if group in SPECIAL else list(POOLED)
    )
    if ablate:
        excluded = set(SPECIAL[ablate])
        columns = [c for c in columns if c not in excluded]
    mask = fit_mask(data, at, first, days, anchored=anchored)
    if mask.sum() < 500 or (data.loc[rows, ISSUE] < at).any():
        raise DataContractError("model fit has too few mature labels or postdates a prediction")
    target = data.loc[mask, LABEL]
    if anchored:
        target = target - data.loc[mask, DA_PRICE]
    estimator = (
        make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            Ridge(alpha=30),
        )
        if model == "ridge"
        else XGBRegressor(
            n_estimators=config["boosting_rounds"],
            max_depth=3,
            learning_rate=0.055,
            min_child_weight=15,
            reg_lambda=4,
            objective="reg:absoluteerror",
            random_state=config["seed"],
            tree_method="hist",
            n_jobs=1,
        )
    )
    estimator.fit(X.loc[mask, columns], target)
    prediction = estimator.predict(X.loc[rows, columns])
    if anchored:
        prediction = prediction + data.loc[rows, DA_PRICE].to_numpy()
    return prediction, estimator, columns, int(mask.sum()), perf_counter() - start


def static_weights(y, experts, anchor):
    """Convex weights selected by MAE on mature 2025 forecasts."""
    from scipy.optimize import minimize

    keep = np.isfinite(y) & np.isfinite(experts).all(axis=1) & np.isfinite(anchor)
    A = experts[keep] - anchor[keep, None]
    b = y[keep] - anchor[keep]
    if len(b) < 500:
        raise DataContractError("too few complete forecasts for static spread weights")
    uniform = np.full(A.shape[1], 1 / A.shape[1])
    scale = max(1.0, np.median(np.abs(b)))
    result = minimize(
        lambda w: np.mean(np.abs(A @ w - b)) / scale + 0.001 * (w @ w),
        uniform,
        bounds=[(0, 1)] * len(uniform),
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        method="SLSQP",
    )
    return np.clip(result.x, 0, 1) / np.clip(result.x, 0, 1).sum() if result.success else uniform


def _mean(values, axis=0):
    finite = np.isfinite(values)
    count = finite.sum(axis=axis)
    return np.divide(
        np.where(finite, values, 0).sum(axis=axis),
        count,
        out=np.zeros_like(count, dtype=float),
        where=count > 0,
    )


@dataclass(frozen=True)
class ReleasedHistory:
    issue: np.ndarray
    release: np.ndarray
    order: np.ndarray

    @classmethod
    def build(cls, frame):
        issues = frame[ISSUE].dt.as_unit("ns").astype("int64").to_numpy()
        release = frame[RELEASE].dt.as_unit("ns").astype("int64").to_numpy()
        finite = frame[RELEASE].notna().to_numpy() & frame[LABEL].notna().to_numpy()
        if (release[finite] <= issues[finite]).any():
            raise FutureInformationError("feedback must follow the forecast's own issuance")
        order = np.flatnonzero(finite)
        order = order[np.argsort(release[order], kind="stable")]
        return cls(issues, release[order], order)

    def blocks(self, days=None):
        high = np.searchsorted(self.release, self.issue, side="right")
        low = (
            np.searchsorted(self.release, self.issue - int(days * 86400e9), side="left")
            if days
            else np.zeros(len(high), dtype=int)
        )
        changes = np.flatnonzero(np.r_[True, (np.diff(high) != 0) | (np.diff(low) != 0), True])
        for i, stop in pairwise(changes):
            yield slice(i, stop), self.order[low[i] : high[i]], high[i]


def bias_path(history, values, y, regimes, method, days):
    """Correction uses errors of the forecasts actually issued, grouped by release clock."""
    errors = y[:, None] - np.atleast_2d(values.T).T
    correction = np.zeros_like(errors)
    previous = 0
    ewma = np.zeros(errors.shape[1], dtype=float)
    alpha = 2.0 / (days + 1)
    for block, available, end in history.blocks(None if method == "ewma" else days):
        residuals = errors[available]
        if method == "ewma" and end > previous:
            batch = errors[history.order[previous:end]]
            ewma = np.where(
                np.isfinite(batch).any(axis=0), (1 - alpha) * ewma + alpha * _mean(batch), ewma
            )
            correction[block] = ewma
        elif method == "ewma":
            correction[block] = ewma
        elif len(available):
            if method == "median":
                correction[block] = [
                    np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0
                    for col in residuals.T
                ]
            elif method == "regime":
                for regime in range(5):
                    mask = regimes[block] == regime
                    prior = residuals[regimes[available] == regime]
                    correction[block][mask] = _mean(prior) if len(prior) >= 48 else _mean(residuals)
            else:
                correction[block] = _mean(residuals)
        previous = end
    return np.clip(correction, -120, 120)


def adaptive_path(history, candidates, y, days, *, hard=False):
    errors = np.abs(y[:, None] - candidates)
    estimates = np.full(len(y), MISSING)
    weights = np.zeros_like(candidates)
    for block, past, _ in history.blocks(days):
        if len(past) >= 96:
            samples = errors[past]
            avg = _mean(samples)
            avg[np.isfinite(samples).sum(axis=0) < 48] = np.inf
            finite = np.isfinite(avg)
            if finite.any():
                scale = max(2.0, 0.15 * np.median(avg[finite]))
                allocation = np.exp(-(avg - avg[finite].min()) / scale)
            else:
                allocation = np.ones(candidates.shape[1])
        else:
            allocation = np.ones(candidates.shape[1])
        known = np.isfinite(candidates[block])
        row_weights = np.where(known, allocation, 0)
        totals = row_weights.sum(axis=1)
        if hard:
            winner = row_weights.argmax(axis=1)
            row_weights = np.where(np.eye(row_weights.shape[1])[winner].astype(bool) & known, 1, 0)
            totals = row_weights.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            weights[block] = np.divide(
                row_weights,
                totals[:, None],
                out=np.zeros_like(row_weights, dtype=float),
                where=totals[:, None] > 0,
            )
        estimates[block] = np.where(
            totals > 0,
            np.nansum(candidates[block] * weights[block], axis=1),
            MISSING,
        )
    return estimates, weights


def shrink_path(history, forecast, anchor, actual, days, fractions):
    variants = anchor[:, None] + (forecast - anchor)[:, None] * np.asarray(fractions)[None, :]
    estimates = anchor.copy()
    alphas = np.zeros(len(anchor))
    for block, past, _ in history.blocks(days):
        matched = past[np.isfinite(variants[past]).all(axis=1)]
        if len(matched) >= 96:
            loss = np.abs(variants[matched] - actual[matched, None]).mean(axis=0)
            choice = int(loss.argmin())
            estimates[block] = variants[block, choice]
            alphas[block] = fractions[choice]
    return estimates, alphas


def _fixed(data, matrices, first, cutoff, rows, cfg, *, compare_features=True):
    features_main = matrices["sparse"]
    tasks = [
        ("P7_direct", "sparse", "tree", "pooled", False, None),
        ("M05", "sparse", "tree", "pooled", True, None),
        ("A_ridge", "sparse", "ridge", "pooled", True, None),
        *((f"M06_{expert}", "sparse", "tree", expert, True, None) for expert in EXPERT_NAMES),
    ]
    if compare_features:
        tasks.extend(
            (f"Weather_{mode}", mode, "tree", "pooled", True, None)
            for mode in matrices
            if mode != "sparse"
        )
        tasks.extend((f"No_{group}", "sparse", "tree", "pooled", True, group) for group in SPECIAL)

    def fit(task):
        name, feature_set, model, group, anchored, removal = task
        X = matrices[feature_set] if feature_set != "sparse" else features_main
        values, estimator, columns, n, seconds = _fit_predict(
            data,
            X,
            rows,
            cutoff,
            first,
            cfg,
            model=model,
            group=group,
            anchored=anchored,
            ablate=removal,
        )
        return name, values, estimator, columns, n, seconds

    with ThreadPoolExecutor(max_workers=3) as pool:
        outcomes = list(pool.map(fit, tasks))
    return (
        pd.DataFrame({name: values for name, values, *_ in outcomes}, index=data.index[rows]),
        {name: (estimator, columns) for name, _, estimator, columns, *_ in outcomes},
        [
            {"model": name, "fit_cutoff": cutoff.isoformat(), "n": n, "seconds": seconds}
            for name, _, _, _, n, seconds in outcomes
        ],
    )


def _schedule(data, X, first, left, right, cfg, *, every, days, group="pooled"):
    dates = [left, *pd.date_range(left, right, freq=every, inclusive="neither"), right]
    forecasts = pd.Series(np.nan, index=data.index, dtype=float)
    receipts = []
    for cutoff, stop in pairwise(dates):
        rows = data[ISSUE].between(cutoff, stop, inclusive="left")
        if not rows.any():
            continue
        estimate, _, _, n, seconds = _fit_predict(
            data,
            X,
            rows,
            cutoff,
            first,
            cfg,
            days=days,
            group=group,
        )
        forecasts.loc[rows] = estimate
        name = f"R_{every}_{days if days is not None else 'full'}_{group}"
        receipts.append(
            {
                "model": name,
                "fit_cutoff": cutoff.isoformat(),
                "n": n,
                "seconds": seconds,
                "last_label_observed": data.loc[
                    fit_mask(data, cutoff, first, days, anchored=True), RELEASE
                ]
                .max()
                .isoformat(),
            }
        )
    return forecasts, receipts


def _scheduled_grid(data, X, first, left, right, cfg, candidates):
    def run(choice):
        name, every, days = choice
        preds, receipts = _schedule(data, X, first, left, right, cfg, every=every, days=days)
        return name, preds, receipts

    with ThreadPoolExecutor(max_workers=4) as pool:
        runs = list(pool.map(run, candidates))
    return pd.DataFrame({name: values for name, values, _ in runs}), [
        row for _, _, rows in runs for row in rows
    ]


def _meta(data):
    return data[["forecast_id", ISSUE, "delivery_start", RELEASE, LABEL, DA_PRICE, ID_PRICE]].copy()


def _combine(frame, regimes, fixed, best_expert, cfg, settings=None):
    columns = [f"M06_{name}" for name in EXPERT_NAMES]
    experts = frame[columns].to_numpy()
    actual, auction = frame[LABEL].to_numpy(), frame["M04"].to_numpy()
    hist = ReleasedHistory.build(frame)
    frame["M06"] = frame[columns[best_expert]]
    frame["M07"] = experts @ fixed
    variants = {}
    audits = {}
    options = settings or {}
    gate_days = [options["gate"]] if settings else cfg["gate_windows_days"]
    bias_cases = (
        [(options["bias_method"], options["bias_window"])]
        if settings
        else [
            (method, days)
            for method in ("mean", "median", "ewma", "regime", "anchored")
            for days in cfg["bias_windows_days"]
        ]
    )
    for days in gate_days:
        variants[f"gate_{days}"], audits[f"gate_{days}"] = adaptive_path(
            hist, experts, actual, days
        )
        benchmark_experts = np.column_stack((experts, auction, frame["A_ridge"]))
        variants[f"bench_{days}"], audits[f"bench_{days}"] = adaptive_path(
            hist,
            benchmark_experts,
            actual,
            days,
        )
        variants[f"hard_{days}"], audits[f"hard_{days}"] = adaptive_path(
            hist, experts, actual, days, hard=True
        )
    for method, days in bias_cases:
        variant = f"bias_{method}_{days}"
        base = auction[:, None] if method == "anchored" else experts
        correction = bias_path(
            hist, base, actual, regimes, "ewma" if method == "anchored" else method, days
        )
        variants[variant] = (
            auction + correction[:, 0] if method == "anchored" else (experts + correction) @ fixed
        )
        audits[variant] = (
            np.repeat(correction, len(EXPERT_NAMES), axis=1) if method == "anchored" else correction
        )
    if settings:
        g = settings["gate"]
        b = f"bias_{settings['bias_method']}_{settings['bias_window']}"
        frame["M08"] = variants[f"gate_{g}"]
        frame["P7_hard"] = variants[f"hard_{g}"]
        frame["M09"] = frame["M07"] if settings["bias"] == "none" else variants[b]
        frame["M10"] = variants[f"bench_{g}"]
        frame["Shrink"], alpha = shrink_path(
            hist,
            frame["M08"].to_numpy(),
            auction,
            actual,
            g,
            cfg["spread_fractions"],
        )
        frame["Direct_bias"] = (
            frame["P7_direct"]
            + bias_path(
                hist,
                frame["P7_direct"].to_numpy(),
                actual,
                regimes,
                "median",
                settings["bias_window"],
            )[:, 0]
        )
        return frame, {
            "five": audits[f"gate_{g}"],
            "seven": audits[f"bench_{g}"],
            "correction": np.zeros_like(experts) if settings["bias"] == "none" else audits[b],
            "alpha": alpha,
        }
    return frame, variants


def _skill(frame, columns, left, cutoff):
    valid = frame[ISSUE].ge(left) & frame[ISSUE].lt(cutoff) & frame[RELEASE].lt(cutoff)
    eligible = frame.loc[valid, [LABEL, "M04", *[name for name in columns if name != "M04"]]]
    eligible = eligible.dropna()
    error = eligible[list(columns)].sub(eligible[LABEL], axis=0).abs().mean()
    return error.sort_values(kind="stable"), len(eligible)


def _freeze(dev, regimes, schedule_options, scheduled, cfg, left, cutoff):
    mask = dev[ISSUE].lt(left) & dev[RELEASE].lt(left)
    names = [f"M06_{name}" for name in EXPERT_NAMES]
    weights = static_weights(
        dev.loc[mask, LABEL].to_numpy(),
        dev.loc[mask, names].to_numpy(),
        dev.loc[mask, "M04"].to_numpy(),
    )
    best_scores, _ = _skill(dev.loc[mask], names, dev[ISSUE].min(), left)
    static_best = names.index(str(best_scores.index[0]))
    dev, variants = _combine(dev, regimes, weights, static_best, cfg)
    dev = pd.concat([dev, pd.DataFrame(variants, index=dev.index)], axis=1)
    scores, n = _skill(dev, [f"gate_{d}" for d in cfg["gate_windows_days"]], left, cutoff)
    gate = int(scores.index[0].split("_")[-1])
    bias_names = [name for name in variants if name.startswith("bias_")]
    correction, _ = _skill(dev, ["M07", *bias_names], left, cutoff)
    best_bias = str(correction.index[0])
    bias_method, bias_days = best_bias.split("_")[1:] if best_bias != "M07" else ("median", "28")
    schedule_join = dev.join(scheduled)
    ranking, _ = _skill(schedule_join, list(scheduled), left, cutoff)
    chosen_schedule = next(choice for choice in schedule_options if choice[0] == ranking.index[0])
    settings = {
        "gate": gate,
        "bias": "none" if best_bias == "M07" else best_bias,
        "bias_method": bias_method,
        "bias_window": int(bias_days),
        "schedule": list(chosen_schedule),
        "static_weights": weights.tolist(),
        "static_best": static_best,
        "validation_n": n,
    }
    dev, _ = _combine(
        dev.drop(columns=list(variants)), regimes, weights, static_best, cfg, settings
    )
    dev = dev.join(scheduled)
    dev["M11"] = dev[chosen_schedule[0]]
    finalist_columns = ["M04", "M05", "A_ridge", "M06", "M07", "M08", "M09", "M10", "M11", "Shrink"]
    final_scores, n = _skill(dev, finalist_columns, left, cutoff)
    settings["selected"] = str(final_scores.index[0])
    settings["winner_matched_n"] = n
    scored = (
        pd.concat(
            [
                v.rename("mae").to_frame().assign(selection=k)
                for k, v in (
                    ("gate", scores),
                    ("bias", correction),
                    ("schedule", ranking),
                    ("combined", final_scores),
                )
            ]
        )
        .rename_axis("candidate")
        .reset_index()
    )
    return settings, dev, scored


def run(reference: Path, output: Path, weather: Path | None, config_path: Path):
    ref, reference_run, data, p6 = load_reference(reference)
    cfg = load_yaml(config_path)
    if (
        ref["commit"] != cfg["reference_commit"]
        or reference_run["holdout"]["target"] != cfg["target"]
    ):
        raise DataContractError("reference commit or target differs from the declared protocol")
    first, initial, validation, cutoff, as_of, confirmation = [
        pd.Timestamp(cfg[name])
        for name in (
            "fit_start",
            "initial_cutoff",
            "validation_start",
            "test_start",
            "observations_as_of",
            "confirmation_start",
        )
    ]
    end = pd.Timestamp(reference_run["tested_issue_end_exclusive"])
    if end > confirmation:
        raise FutureInformationError("independent confirmation period is reserved")
    output.mkdir(parents=True, exist_ok=False)
    matrices, weather_clocks, archive_hashes = features(data, weather)
    regime = _rank_regime(matrices["sparse"])
    calibration = data[ISSUE].between(initial, cutoff, inclusive="left")
    test = data[ISSUE].between(cutoff, end, inclusive="left")
    fixed_dev, _, dev_log = _fixed(data, matrices, first, initial, calibration, cfg)
    dev = _meta(data.loc[calibration]).join(fixed_dev)
    dev["M04"] = dev[DA_PRICE]
    options = (
        [("R_expanding", "MS", None)]
        + [
            (f"R_month_{days}", "MS", days)
            for days in cfg["validation_windows_days"]
            if days is not None
        ]
        + [("R_week_180", "W-MON", 180), ("R_week_365", "W-MON", 365)]
    )
    scheduled, schedule_logs = _scheduled_grid(
        data,
        matrices["sparse"],
        first,
        validation,
        cutoff,
        cfg,
        options,
    )
    settings, dev, validation_scores = _freeze(
        dev,
        regime[calibration],
        options,
        scheduled,
        cfg,
        validation,
        cutoff,
    )
    _write(
        output / "frozen.json",
        {
            "configuration": cfg,
            "configuration_sha256": _digest(config_path),
            "reference_manifest_sha256": _digest(reference / "reference.json"),
            "weather_run_sha256": archive_hashes,
            "selected": settings,
            "selected_without_2026": True,
            "evidence": "Exploratory reuse of inspected 2026 holdout",
        },
    )
    validation_scores.to_parquet(output / "validation.parquet", index=False)
    dev.to_parquet(output / "predictions_2025.parquet", index=False)
    print(f"Frozen on development only. Validation selected {settings['selected']}.", flush=True)

    fixed_test, final_models, fixed_logs = _fixed(data, matrices, first, cutoff, test, cfg)
    panel = pd.concat(
        [_meta(data.loc[calibration]).join(fixed_dev), _meta(data.loc[test]).join(fixed_test)]
    )
    if (panel.loc[test.reindex(panel.index), RELEASE] > as_of).any():
        raise FutureInformationError("unmatured target in the reserved assessment samples")
    panel["M04"] = panel[DA_PRICE]
    panel, details = _combine(
        panel,
        regime[panel.index],
        np.asarray(settings["static_weights"]),
        settings["static_best"],
        cfg,
        settings,
    )
    test_panel = panel.loc[panel[ISSUE].ge(cutoff)].copy()
    test_schedules, test_logs = _scheduled_grid(
        data,
        matrices["sparse"],
        first,
        cutoff,
        end,
        cfg,
        options,
    )
    test_panel = test_panel.join(test_schedules)
    test_panel["M11"] = test_panel[settings["schedule"][0]]
    every, days = settings["schedule"][1:]

    def refit_expert(name):
        pred, log = _schedule(
            data, matrices["sparse"], first, cutoff, end, cfg, every=every, days=days, group=name
        )
        return pred, log

    with ThreadPoolExecutor(max_workers=3) as pool:
        refit = list(pool.map(refit_expert, EXPERT_NAMES))
    refit_columns = np.column_stack([pred.reindex(test_panel.index) for pred, _ in refit])
    refit_dev = dev[[f"M06_{key}" for key in EXPERT_NAMES]].to_numpy()
    refit_panel = pd.concat([dev, test_panel])
    refit_matrix = np.vstack([refit_dev, refit_columns])
    test_panel["Retrained_fixed_weights"] = refit_columns @ np.asarray(settings["static_weights"])
    test_panel["Retrained_adaptive"] = adaptive_path(
        ReleasedHistory.build(refit_panel),
        refit_matrix,
        refit_panel[LABEL].to_numpy(),
        settings["gate"],
    )[0][-len(test_panel) :]
    test_panel["M12"] = test_panel[settings["selected"]]
    p6_columns = [c for c in p6 if c.startswith("B") or c.endswith("_prediction") or c == "hedge"]
    p6_columns = [
        c
        for c in p6_columns
        if c
        in {f"B{i:02}" for i in range(1, 17)}
        | {"hedge", *(f"{name}_prediction" for name in EXPERT_NAMES)}
    ]
    original = p6[["forecast_id", LABEL, "extreme_low", "extreme_high", *p6_columns]]
    original = original.rename(
        columns={LABEL: "reference_target", **{c: "P6_" + c for c in p6_columns}}
    )
    test_panel = test_panel.merge(
        original, on="forecast_id", how="left", validate="one_to_one"
    ).set_axis(test_panel.index)
    if not test_panel[LABEL].eq(test_panel.pop("reference_target")).all():
        raise DataContractError(
            "Phase 7 results must have identical outcomes to the frozen holdout"
        )
    for alias, column in (("M01", "P6_B04"), ("M02", "P6_B13"), ("M03", "P6_B03")):
        test_panel[alias] = test_panel[column]
    test_panel["regime_code"] = regime[test_panel.index]
    test_panel = test_panel.join(weather_clocks)
    test_panel.to_parquet(output / "predictions_2026.parquet", index=False)
    forward = test_panel[["forecast_id", ISSUE, RELEASE]].copy()
    for i, expert in enumerate((*EXPERT_NAMES, "day_ahead", "ridge")):
        forward[f"weight_{expert}"] = details["seven"][-len(forward) :, i]
        if i < len(EXPERT_NAMES):
            forward[f"bias_{expert}"] = details["correction"][-len(forward) :, i]
            forward[f"five_weight_{expert}"] = details["five"][-len(forward) :, i]
    forward["shrinkage"] = details["alpha"][-len(forward) :]
    forward.to_parquet(output / "decision_audit.parquet", index=False)
    monthly_log = (
        dev_log + fixed_logs + schedule_logs + test_logs + [r for _, log in refit for r in log]
    )
    pd.DataFrame(monthly_log).to_parquet(output / "fit_log.parquet", index=False)
    shap_groups(test_panel, matrices["sparse"], final_models).to_parquet(
        output / "shap.parquet",
        index=False,
    )
    _write(
        output / "receipt.json",
        {
            "target": "German ID-AEP",
            "test_products": len(test_panel),
            "first_issue": cutoff.isoformat(),
            "last_issue": test_panel[ISSUE].max().isoformat(),
            "reference": ref["commit"],
            "independent_confirmation_from": confirmation.isoformat(),
            "daily_weather_runs": len(archive_hashes),
            "fitted_model_count": len(monthly_log),
            "selected": settings,
            "execution": "Unmeasured",
        },
    )
    print(f"Saved {len(test_panel):,} exploratory forecasts to {output}", flush=True)


def shap_groups(panel, X, models):
    import xgboost as xgb

    rows = []
    sample = panel.index[:: max(1, len(panel) // 384)][:384]
    for key in ("M05", *(f"M06_{name}" for name in EXPERT_NAMES)):
        model, columns = models[key]
        phi = model.get_booster().predict(
            xgb.DMatrix(X.loc[sample, columns], nthread=1), pred_contribs=True
        )
        for i, field in enumerate(columns):
            group = next((name for name, cols in SPECIAL.items() if field in cols), "common")
            rows.append(
                {
                    "strategy": key,
                    "group": group,
                    "feature": field,
                    "mean_abs_shap": float(np.abs(phi[:, i]).mean()),
                    "n": len(sample),
                }
            )
    return pd.DataFrame(rows)
