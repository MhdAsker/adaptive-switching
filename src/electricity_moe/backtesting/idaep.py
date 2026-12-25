"""Fit, freeze, and evaluate a separate delayed-feedback ID-AEP experiment."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from electricity_moe.backtesting.phase3_experiment import ExperimentConfig, evaluate_replay
from electricity_moe.backtesting.walk_forward import (
    _events,
    _inputs,
    _static,
    policies,
    walk_forward,
)
from electricity_moe.config import load_yaml
from electricity_moe.data.errors import DataContractError
from electricity_moe.data.idaep_snapshots import WEATHER_FEATURES, verify_snapshots
from electricity_moe.evaluation.statistical_tests import (
    block_intervals,
    diebold_mariano,
    paired_days,
)
from electricity_moe.features.expert_inputs import DA_PRICE, ID_PRICE, ISSUE, build_expert_features
from electricity_moe.models.base import BaseExpert
from electricity_moe.models.sample_weighting import RegimeRelevance, sample_weights
from electricity_moe.models.training import EXPERTS
from electricity_moe.online.state import OnlineConfig

LABEL = "actual_price"
RELEASE = "target_observed_at"
MONTH = "issuance_month_utc"
MODEL = dict(EXPERTS, full_xgboost=BaseExpert)
REMOVED_MOMENTUM = (
    "id_lag_15m",
    "id_lag_60m",
    "price_change_15m",
    "price_change_60m",
    "price_acceleration",
    "price_volatility",
    "price_ewm",
    "price_obs_count",
)
WEATHER_REGIMES = {
    "wind": {"wind_speed_ms": (1, 5, 6)},
    "solar": {"shortwave_radiation_wm2": (1, 100, 300), "solar_elevation_deg": (1, 15, 25)},
    "scarcity": {"temperature_c": (-1, 0, 10)},
    "momentum": {"auction_range": (1, 15, 30)},
}


@dataclass(frozen=True)
class Recipe:
    depth: int
    eta: float
    objective: str
    strength: float
    max_days: int
    rounds: int = 170


GRID = [
    Recipe(3, 0.075, "reg:absoluteerror", 0, 730),
    Recipe(5, 0.045, "reg:absoluteerror", 0.75, 730),
    Recipe(5, 0.055, "reg:pseudohubererror", 1.5, 730),
    Recipe(4, 0.065, "reg:absoluteerror", 1.5, 365),
    Recipe(3, 0.060, "reg:pseudohubererror", 0.75, 365),
    Recipe(5, 0.055, "reg:absoluteerror", 0, 365),
]


def _features(data, mode):
    working = data.copy()
    if mode == "market":
        for column in WEATHER_FEATURES:
            if column in working:
                working[column] = np.nan
    matrix = build_expert_features(working)
    matrix.loc[:, list(REMOVED_MOMENTUM)] = np.nan
    matrix["auction_range"] = (matrix[DA_PRICE] - matrix["da_lag_60m"]).abs()
    return matrix


def _eligible(data, cutoff, first):
    return (
        data[ISSUE].ge(first)
        & data[ISSUE].lt(cutoff)
        & data[RELEASE].lt(cutoff)
        & data[LABEL].notna()
    )


def _window(data, features, first, cutoff, max_days):
    mask = _eligible(data, cutoff, max(first, cutoff - pd.Timedelta(days=max_days)))
    X, y = features.loc[mask], data.loc[mask, LABEL]
    if len(y) < 400:
        raise DataContractError("Insufficient mature training labels for the ID-AEP recipes")
    return X, y


def _estimate(name, template, X, y, settings, *, validation=None, spread=False):
    model = MODEL[name](
        objective=template.objective,
        seed=settings["seed"],
        patience=18,
        params={
            "n_estimators": template.rounds,
            "max_depth": template.depth,
            "learning_rate": template.eta,
            "min_child_weight": 10,
            "subsample": 0.85,
            "colsample_bytree": 0.9,
            "reg_lambda": 3,
        },
    )
    weight = None
    if name != "full_xgboost" and template.strength:
        gate = RegimeRelevance(components=WEATHER_REGIMES).fit(X).transform(X)
        weight = sample_weights(gate[name], template.strength)
    if spread:
        admitted = X[DA_PRICE].notna()
        X, y = X.loc[admitted], (y - X[DA_PRICE]).loc[admitted]
    return model.fit(X, y, weight, validation=validation)


def _recipes(data, features, settings, first, original, cutoff):
    validation = _eligible(data, cutoff, original)
    X_val, y_val = features.loc[validation], data.loc[validation, LABEL]

    def select(name):
        losses = []
        for trial in GRID:
            X, y = _window(data, features, first, original, trial.max_days)
            model = _estimate(name, trial, X, y, settings, validation=(X_val, y_val))
            choice = asdict(trial) | {
                "rounds": model.rounds,
                "validation_mae": float((model.predict(X_val) - y_val).abs().mean()),
                "training_n": len(y),
                "validation_n": len(y_val),
                "expert": name,
            }
            losses.append(choice)
        winner = min(losses, key=lambda case: case["validation_mae"])
        recipe = Recipe(**{key: winner[key] for key in asdict(GRID[0])})
        print(f"{name}: development MAE {winner['validation_mae']:.3f}", flush=True)
        return name, recipe, losses

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(select, MODEL))
    return {name: recipe for name, recipe, _ in results}, pd.DataFrame(
        [row for _, _, rows in results for row in rows]
    )


def _predict(data, features, recipes, spec, first, cutoff, selection, rows, out=None):
    X_future = features.loc[rows]
    issued = data.loc[rows, ["forecast_id", ISSUE, "delivery_start", "delivery_end"]].copy()
    issued = issued.assign(
        target_window_end=issued["delivery_end"],
        model_fitted_at=cutoff,
        model_recipe_cutoff=selection,
        model_version="idaep-real-v1",
        stream_id="DE_IDAEP_15m",
        available_at=issued[ISSUE],
        day_ahead_prediction=X_future[DA_PRICE],
        persistence_prediction=X_future[ID_PRICE],
        previous_day_auction_prediction=data.loc[rows, "previous_auction_price"],
    )
    X_train, y_train = _window(data, features, first, cutoff, 4000)
    gate = RegimeRelevance(components=WEATHER_REGIMES).fit(X_train)
    relevance = gate.transform(X_future)
    for name in EXPERTS:
        issued[f"{name}_relevance"] = relevance[name]
    for raw in WEATHER_FEATURES:
        issued[raw] = X_future[raw]
    issued["auction_price_change_60m"] = X_future[DA_PRICE] - X_future["da_lag_60m"]
    for raw in (
        "weather_initialized_at",
        "weather_available_at",
        f"{DA_PRICE}_available_at",
        f"{ID_PRICE}_available_at",
        "observable_price_event_time",
    ):
        if raw in data:
            issued[raw] = data.loc[rows, raw]

    def fit(item):
        name, template = item
        X, y = _window(data, features, first, cutoff, template.max_days)
        model = _estimate(name, template, X, y, spec)
        if out is not None:
            model.save(out / name)
        return name, model.predict(X_future)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for name, estimates in pool.map(fit, recipes.items()):
            issued[f"{name}_prediction"] = estimates
    numeric = list(BaseExpert().features)
    baseline = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        Ridge(alpha=30),
    )
    baseline.fit(X_train[numeric], y_train)
    issued["linear_prediction"] = baseline.predict(X_future[numeric])
    spread = _estimate("full_xgboost", recipes["full_xgboost"], X_train, y_train, spec, spread=True)
    issued["spread_prediction"] = spread.predict(X_future) + X_future[DA_PRICE]
    if out is not None:
        joblib.dump(baseline, out / "ridge.joblib")
        spread.save(out / "spread_xgboost")
        (out / "relevance.json").write_text(json.dumps(gate.bounds, indent=2), encoding="utf-8")
    return issued


def _online(calibration, outcomes, cutoff, start):
    variants = [
        ("12h", OnlineConfig(window_hours=12, history_cap=384, window_count=96)),
        (
            "48h",
            OnlineConfig(
                window_hours=48,
                history_cap=384,
                window_count=192,
                smoothing=0.65,
                penalty=0.025,
                hysteresis=0.025,
            ),
        ),
        (
            "72h",
            OnlineConfig(
                window_hours=72,
                history_cap=384,
                window_count=288,
                smoothing=0.35,
                penalty=0.10,
                hysteresis=0.10,
                loss="ewma",
                ewma_tau_hours=24,
            ),
        ),
    ]
    estimates = []
    for name, config in variants:
        options = policies(config)
        replay = walk_forward(
            calibration,
            outcomes,
            start=start,
            end=cutoff,
            config=config,
            selected_policies={key: options[key] for key in ("B12", "B13")},
        )
        base = replay["forecasts"].merge(
            replay["scored_outcomes"][["forecast_id", LABEL]],
            on="forecast_id",
            validate="many_to_one",
        )
        base["error"] = (base["predicted_price_eur_mwh"] - base[LABEL]).abs()
        for strategy in ("B12", "B13"):
            subset = base.loc[base["strategy_id"].eq(strategy), "error"].dropna()
            estimates.append(
                {"window": name, "strategy_id": strategy, "mae": subset.mean(), "n": len(subset)}
            )
    metrics = pd.DataFrame(estimates)
    if metrics["mae"].isna().any() or metrics["n"].min() < 400:
        raise DataContractError("Too few mature 2025 validation outcomes to tune the gate")
    ranking = metrics.groupby("window")["mae"].mean()
    configs = dict(variants)
    return configs[ranking.idxmin()], str(ranking.idxmin()), metrics


def _extra_strategies(run):
    base = run["forecasts"].loc[run["forecasts"]["strategy_id"].eq("B04")].copy()
    source = run["inputs"].set_index("forecast_id")
    for key, column in (
        ("B16", "previous_day_auction_prediction"),
        ("S01", "spread_prediction"),
    ):
        new = base.assign(
            strategy_id=key, predicted_price_eur_mwh=base["forecast_id"].map(source[column])
        )
        run["forecasts"] = pd.concat([run["forecasts"], new], ignore_index=True)


def _monthly(data, keys):
    values = data.assign(**{MONTH: data[ISSUE].dt.strftime("%Y-%m")})
    rows = []
    for month, window in [("overall", values), *values.groupby(MONTH)]:
        for name in keys:
            reference_name = DA_PRICE if DA_PRICE in window else "day_ahead_prediction"
            valid = window[[name, LABEL, reference_name, "extreme_low", "extreme_high", "B07"]]
            valid = valid.loc[:, ~valid.columns.duplicated()].dropna(subset=[name, LABEL])
            if valid.empty:
                continue
            actual, estimate = valid[LABEL], valid[name]
            errors = estimate - actual
            tp = int(((estimate < 0) & (actual < 0)).sum())
            fp = int(((estimate < 0) & (actual >= 0)).sum())
            fn = int(((estimate >= 0) & (actual < 0)).sum())
            reference = valid[reference_name]
            known = reference.notna()
            tails = errors.loc[(actual < valid["extreme_low"]) | (actual > valid["extreme_high"])]
            fixed = valid["B07"].notna()
            fixed_mae = (valid.loc[fixed, "B07"] - actual[fixed]).abs().mean()
            rows.append(
                {
                    MONTH: month,
                    "strategy_id": name,
                    "n": len(valid),
                    "coverage": len(valid) / len(window),
                    "mae": errors.abs().mean(),
                    "rmse": float(np.sqrt((errors**2).mean())),
                    "median_ae": errors.abs().median(),
                    "bias": errors.mean(),
                    "extreme_n": len(tails),
                    "extreme_mae": tails.abs().mean(),
                    "extreme_rmse": float(np.sqrt((tails**2).mean())),
                    "relative_mae_vs_fixed": (
                        errors[fixed].abs().mean() / fixed_mae - 1 if fixed_mae > 0 else None
                    ),
                    "spearman": spearmanr(actual, estimate).statistic,
                    "kendall": kendalltau(actual, estimate).statistic,
                    "negative_precision": tp / (tp + fp) if tp + fp else None,
                    "negative_recall": tp / (tp + fn) if tp + fn else None,
                    "negative_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                    "spread_direction_n": int(known.sum()),
                    "spread_direction_accuracy": (
                        np.sign(estimate[known] - reference[known])
                        == np.sign(actual[known] - reference[known])
                    ).mean(),
                }
            )
    return pd.DataFrame(rows)


def matched_diagnostics(data, seed, draws):
    """Keep the SDAC-eligible products identical for every displayed comparison."""
    strategies = ("B02", "B03", "B04", "B05", "B07", "B12", "B13", "B15", "S01")
    matched = data.dropna(subset=[LABEL, *strategies])
    if matched.empty:
        raise DataContractError("No common auction-eligible ID-AEP products")
    summary = _monthly(matched, strategies)
    tests = []
    for key in ("B03", "B04", "B07", "B13", "S01"):
        days = paired_days(matched, key, "B02")
        tests.append(
            {
                "strategy": key,
                "baseline": "B02",
                **diebold_mariano(days),
                **block_intervals(days, 3, draws, seed),
            }
        )
    return summary, pd.DataFrame(tests)


def _write_split_manifest(output, data, receipt):
    protocol = receipt["protocol"]
    first = pd.Timestamp(receipt["base_history_start"])
    original = pd.Timestamp(protocol["hyperparameter_fit_cutoff"])
    selection = pd.Timestamp(protocol["recipe_cutoff"])
    test = pd.Timestamp(receipt["tested_issue_start"])
    end = pd.Timestamp(receipt["tested_issue_end_exclusive"])
    observed = pd.Timestamp(protocol["observations_as_of"])
    stages = [
        ("initial_fit", first, original, original),
        ("recipe_selection", original, selection, selection),
        ("static_and_gate_selection", selection, test, test),
        ("eligible_refit_panel", first, test, test),
        ("reserved_test", test, end, observed),
    ]
    features = [ID_PRICE, DA_PRICE, "previous_auction_price"]
    if receipt["mode"] == "weather":
        features += list(WEATHER_FEATURES)
    rows = []
    for stage, left, right, maturation in stages:
        rows_in_stage = data.loc[data[ISSUE].between(left, right, inclusive="left")]
        mature = rows_in_stage[LABEL].notna() & rows_in_stage[RELEASE].lt(maturation)
        rows.append(
            {
                "stage": stage,
                "issue_start_inclusive": left.isoformat(),
                "issue_end_exclusive": right.isoformat(),
                "target_maturity_cutoff": maturation.isoformat(),
                "products": len(rows_in_stage),
                "eligible_target_count": int(mature.sum()),
                "unavailable_target_count": int((~mature).sum()),
                "feature_missing_percent": {
                    name: float(100 * rows_in_stage[name].isna().mean()) for name in features
                },
            }
        )
    taken = {
        "target": "idaep",
        "configuration": protocol,
        "source_hashes": receipt["data"],
        "stages": rows,
        "frozen_models": receipt["models"],
        "excluded_families": [
            "latest revised renewable and load forecasts",
            "realized generation and weather",
            "same-day transaction microstructure",
            "unobservable target feedback",
        ],
    }
    (output / "split_manifest.json").write_text(json.dumps(taken, indent=2), encoding="utf-8")


def refresh_diagnostics(output: Path, dataset: Path | None = None):
    """Regenerate descriptive reports from an already frozen and scored run."""
    data = pd.read_parquet(output / "scored.parquet")
    forecasts = pd.read_parquet(output / "forecasts.parquet", columns=["strategy_id"])
    receipt = json.loads((output / "final_run.json").read_text(encoding="utf-8"))
    spec = receipt["protocol"]
    keys = list(forecasts["strategy_id"].unique()) + [f"{name}_prediction" for name in EXPERTS]
    _save(_monthly(data, keys), output / "monthly.parquet")
    matched, inference = matched_diagnostics(data, spec["seed"], spec["bootstrap_draws"])
    _save(matched, output / "matched_auction.parquet")
    _save(inference, output / "matched_auction_tests.parquet")
    if dataset is not None:
        source = dataset / "snapshots.parquet"
        with source.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != receipt["data"]["snapshots_sha256"]:
            raise DataContractError("Split manifest requires the study's original snapshot")
        _write_split_manifest(output, pd.read_parquet(source), receipt)


def _save(frame, path):
    saved = frame.copy()
    for column in saved.select_dtypes(include="object"):
        if saved[column].map(lambda v: isinstance(v, (list, dict, tuple))).any():
            saved[column] = saved[column].map(
                lambda v: (
                    json.dumps(v, allow_nan=False) if isinstance(v, (list, dict, tuple)) else v
                )
            )
    saved.to_parquet(path, index=False)


def experiment(dataset: Path, output: Path, config_path: Path, mode: str):
    spec = load_yaml(config_path)
    source = dataset / "snapshots.parquet"
    manifest = json.loads((dataset / "dataset.json").read_text(encoding="utf-8"))
    with source.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if manifest["target"] != "idaep" or manifest["snapshots_sha256"] != digest:
        raise DataContractError("ID-AEP dataset manifest does not match the snapshot file")
    data = pd.read_parquet(source)
    verify_snapshots(data)
    clocks = {
        k: pd.Timestamp(spec[k])
        for k in (
            "history_start",
            "weather_history_start",
            "hyperparameter_fit_cutoff",
            "recipe_cutoff",
            "gate_validation_start",
            "test_start",
            "observations_as_of",
        )
    }
    first = clocks["weather_history_start" if mode == "weather" else "history_start"]
    original, selection = clocks["hyperparameter_fit_cutoff"], clocks["recipe_cutoff"]
    start, as_of = clocks["test_start"], clocks["observations_as_of"]
    full_day = data.groupby(RELEASE)[LABEL].agg(["size", "count"])
    complete = full_day.index[(full_day["size"] == full_day["count"]) & (full_day.index <= as_of)]
    if not len(complete):
        raise DataContractError("No complete ID-AEP publication days")
    end = data.loc[data[RELEASE].eq(complete.max()), ISSUE].max() + pd.Timedelta(minutes=15)
    if end <= start:
        raise DataContractError("No observable ID-AEP holdout dates")
    if mode == "weather" and manifest["weather_run_count"] < 100:
        raise DataContractError(
            "Archived weather coverage is not adequate to run the weather study"
        )
    output.mkdir(parents=True, exist_ok=False)
    features = _features(data, mode)
    recipes, trials = _recipes(data, features, spec, first, original, selection)
    candidates = data[ISSUE].between(selection, start, inclusive="left")
    calibration = _predict(data, features, recipes, spec, first, selection, selection, candidates)
    outcomes = data[["forecast_id", LABEL, RELEASE]].loc[data[LABEL].notna()].copy()
    result, labels = _inputs(calibration, outcomes, start)
    ids, feedback = _events(result, labels)
    static = _static((ids[key], value) for key, value in feedback.items())
    settings, window_name, sensitivity = _online(
        calibration, outcomes, start, clocks["gate_validation_start"]
    )
    frozen = {
        "data": manifest,
        "mode": mode,
        "protocol": spec,
        "tested_issue_start": start.isoformat(),
        "tested_issue_end_exclusive": end.isoformat(),
        "base_history_start": first.isoformat(),
        "models": {name: asdict(value) for name, value in recipes.items()},
        "gate": settings.model_dump(),
        "selected_gate": window_name,
        "static_expert": static[0],
        "static_weights": static[1].tolist(),
    }
    (output / "frozen.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    _save(trials, output / "model_selection.parquet")
    _save(sensitivity, output / "sensitivity.parquet")
    test = data[ISSUE].between(start, end, inclusive="left")
    print(
        f"Frozen {mode} ID-AEP specification. Refit and replay {test.sum():,} holdout issuances.",
        flush=True,
    )
    issued = _predict(
        data, features, recipes, spec, first, start, selection, test, output / "models"
    )
    training = data.loc[_eligible(data, start, first), LABEL]
    lower, upper = training.quantile([0.05, 0.95])
    outcomes = outcomes.assign(extreme_low=lower, extreme_high=upper)
    run = walk_forward(
        pd.concat([calibration, issued], ignore_index=True),
        outcomes,
        start=start,
        end=as_of + pd.Timedelta(milliseconds=1),
        config=settings,
        frozen_static=static,
    )
    _extra_strategies(run)
    config = ExperimentConfig(
        seed=spec["seed"], bootstrap_draws=spec["bootstrap_draws"], online=settings
    )
    report = evaluate_replay(run, config, comparisons=spec["primary_comparisons"])
    keys = list(run["forecasts"]["strategy_id"].unique()) + [
        f"{name}_prediction" for name in EXPERTS
    ]
    report["monthly"] = _monthly(report["scored"], keys)
    report["matched_auction"], report["matched_auction_tests"] = matched_diagnostics(
        report["scored"], spec["seed"], spec["bootstrap_draws"]
    )
    for name, frame in {**run, **report}.items():
        _save(frame, output / f"{name}.parquet")
    receipt = {
        **frozen,
        "holdout": {
            "target": "idaep",
            "provider": "Netztransparenz",
            "is_synthetic": False,
            "train_end": start.isoformat(),
            "training_labels": len(training),
            "test_issuances": int(test.sum()),
            "test_observed": len(run["scored_outcomes"]),
            "target_release_rule": spec["target_release_assumption"],
            "execution": "Unavailable: no timestamped bids, quotes or executions for ID-AEP",
            "missing_percent": {
                col: float(100 * features.loc[test, col].isna().mean())
                for col in [ID_PRICE, DA_PRICE, *WEATHER_FEATURES]
            },
        },
    }
    (output / "final_run.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    _write_split_manifest(output, data, receipt)
    print(f"Saved real-data {mode} results to {output}", flush=True)
    return receipt
