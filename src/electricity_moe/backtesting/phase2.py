"""Replay nested static forecasts and export validation-only Phase 2 results."""

from __future__ import annotations

import json
import platform
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import xgboost
from pydantic import BaseModel, Field

from electricity_moe.backtesting.splits import PurgedWalkForwardSplit
from electricity_moe.data.errors import DataContractError, LicensedDataRequiredError
from electricity_moe.data.time import to_utc
from electricity_moe.evaluation.expert_diagnostics import grouped_permutation, shap_tables
from electricity_moe.evaluation.expert_metrics import (
    ACTUAL,
    EXPERT_PREDICTIONS,
    diversity,
    evaluate,
    oracle,
    slices,
)
from electricity_moe.features.expert_inputs import FULL, ID_PRICE, ISSUE, build_expert_features
from electricity_moe.models.baselines import reference_predictions, ridge_baseline
from electricity_moe.models.sample_weighting import RegimeRelevance
from electricity_moe.models.training import (
    EXPERTS,
    InnerData,
    TrainingConfig,
    fit_choice,
    tune,
    variants,
)

MARKET_OVERVIEW = (
    "wind_forecast_mw",
    "solar_forecast_mw",
    "load_forecast_mw",
    "residual_load_mw",
    "price_volatility",
)

TARGET = "target_price_eur_mwh"
OBSERVED = "target_observed_at"
BASELINES = (
    "persistence_prediction",
    "day_ahead_prediction",
    "full_xgboost_prediction",
    "linear_prediction",
    "equal_weight_prediction",
    "best_static_prediction",
)


class Phase2Config(BaseModel, extra="forbid"):
    model_version: str = "phase2-v1"
    initial_train_days: int = Field(default=365, ge=2)
    inner_validation_days: int = Field(default=30, ge=1)
    validation_days: int = Field(default=30, ge=1)
    purge_minutes: int = Field(default=60, ge=0)
    rolling_train_days: int | None = Field(default=None, ge=2)
    training: TrainingConfig = Field(default_factory=TrainingConfig)


class DatasetManifest(BaseModel, extra="forbid"):
    source: str = Field(min_length=1)
    license_basis: str = Field(min_length=1)
    methodology_version: str = Field(min_length=1)
    availability_audit: str = Field(min_length=1)
    target: Literal["epex_id1_15m", "id1_style_15m"]
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


def _development(frame: pd.DataFrame, test_start: pd.Timestamp) -> pd.DataFrame:
    required = {
        ISSUE,
        "delivery_start",
        "delivery_end",
        OBSERVED,
        TARGET,
        "data_kind",
        "bidding_zone",
    }
    if required - set(frame):
        raise DataContractError(f"missing dataset columns: {sorted(required - set(frame))}")
    frame = frame.reset_index(drop=True)
    issue = to_utc(frame[ISSUE])
    if issue.isna().any() or test_start.tzinfo is None:
        raise DataContractError(
            "issue timestamps and reserved test boundary must be timezone aware"
        )
    data = frame.loc[issue < test_start].copy()
    data[ISSUE] = issue.loc[data.index]
    data = data.sort_values(ISSUE).reset_index(drop=True)
    if data.empty:
        raise DataContractError("no development data before the reserved test boundary")
    if not data["bidding_zone"].eq("DE_LU").all():
        raise DataContractError("Phase 2 requires one DE_LU quarter-hour series")
    for column in ("delivery_start", "delivery_end", OBSERVED):
        data[column] = to_utc(data[column])
    start = data["delivery_start"]
    expected_end = start - pd.Timedelta(minutes=30)
    if (
        (start - data[ISSUE] != pd.Timedelta(hours=1)).any()
        or (data["delivery_end"] - start != pd.Timedelta(minutes=15)).any()
        or (start != start.dt.floor("15min")).any()
        or data[OBSERVED].isna().any()
        or (data[OBSERVED] < expected_end).any()
    ):
        raise DataContractError("incorrect issuance, delivery interval, or label maturity")
    data[TARGET] = pd.to_numeric(data[TARGET], errors="raise").astype(float)
    if np.isinf(data[TARGET]).any():
        raise DataContractError("infinite target prices")
    # Keep snapshots for history but mask targets not yet observable at the reserved boundary.
    data.loc[data[OBSERVED] >= test_start, TARGET] = np.nan
    return data


def _split(data: pd.DataFrame, config: Phase2Config, boundary: pd.Timestamp):
    duration = timedelta(days=config.validation_days)
    rolling = config.rolling_train_days
    splitter = PurgedWalkForwardSplit(
        initial_train=timedelta(days=config.initial_train_days),
        validation=duration,
        step=duration,
        purge=timedelta(minutes=config.purge_minutes),
        mode="rolling" if rolling is not None else "expanding",
        rolling_train=timedelta(days=rolling) if rolling is not None else None,
    )
    coverage_end = data[ISSUE].iloc[-1] + pd.Timedelta(minutes=15)
    for fold in splitter.split(data, coverage_end=min(coverage_end, boundary)):
        train = data.iloc[fold.train].dropna(subset=[TARGET])
        outer = data.iloc[fold.validation]
        outer = outer.loc[outer[OBSERVED] < boundary]
        if len(train) < config.training.min_train_labels or not outer[TARGET].notna().any():
            continue
        inner_start = fold.train_end - timedelta(days=config.inner_validation_days)
        fit = train.loc[(train[ISSUE] < inner_start) & (train[OBSERVED] <= inner_start)]
        calibrate = train.loc[train[ISSUE] >= inner_start]
        if len(fit) >= config.training.min_train_labels and len(calibrate) >= 2:
            yield fold, train, fit, calibrate, outer


def _forecast_fold(X, train, fit, calibrate, outer, config, fold_dir, static):
    settings = config.training
    models, trials, diagnostics = {}, {}, {}
    xtrain, ytrain = X.loc[train.index], train[TARGET]
    inner_x = X.loc[fit.index]
    inner = InnerData(
        inner_x,
        fit[TARGET],
        (X.loc[calibrate.index], calibrate[TARGET]),
        RegimeRelevance().fit(inner_x).transform(inner_x),
    )
    relevance = RegimeRelevance().fit(xtrain)
    train_relevance = relevance.transform(xtrain)
    xv = X.loc[outer.index]
    prediction = reference_predictions(xv)
    pooled, search = tune("full_xgboost", inner, settings)
    choices = {"full_xgboost": pooled}
    trials["full_xgboost"] = [asdict(c) for c in search]
    for expert in EXPERTS:
        choice, search = tune(expert, inner, settings, (pooled.objective,))
        choices[expert] = choice
        trials[expert] = [asdict(c) for c in search]
    for name, choice in choices.items():
        model = fit_choice(name, choice, xtrain, ytrain, train_relevance, settings)
        prediction[f"{name}_prediction"] = model.predict(xv)
        if fold_dir is not None:
            model.save(fold_dir / name)
        models[name] = model
    if static is None:
        static = min(EXPERTS, key=lambda name: choices[name].mae)
    prediction["best_static_expert"] = static
    prediction["best_static_prediction"] = prediction[f"{static}_prediction"]
    prediction["equal_weight_prediction"] = prediction.loc[:, list(EXPERT_PREDICTIONS)].mean(axis=1)
    ridge, ridge_meta = ridge_baseline(
        xtrain,
        ytrain,
        fit.index,
        calibrate.index,
        settings.tuning_trials * 3,
    )
    prediction["linear_prediction"] = ridge.predict(xv[list(FULL)])
    if fold_dir is not None:
        joblib.dump(ridge, fold_dir / "ridge.joblib")
    for method in ("quantile", "rule", "ramp"):
        estimator = relevance if method == "quantile" else RegimeRelevance(method).fit(xtrain)
        scores = estimator.transform(xv)
        columns = {c: f"{c}_relevance" if method == "quantile" else f"{method}_{c}" for c in scores}
        prediction = prediction.join(scores.rename(columns=columns))
        diagnostics[f"{method}_bounds"] = estimator.bounds
    prediction["high_residual_load"] = xv["residual_load_mw"] >= xtrain[
        "residual_load_mw"
    ].quantile(0.8)
    diagnostics.update(
        choices={name: asdict(c) for name, c in choices.items()},
        trials=trials,
        ridge=ridge_meta,
        static_expert=static,
        missing_training=xtrain.isna().sum().to_dict(),
    )
    return models, choices, train_relevance, prediction, diagnostics, static


def run_validation(
    frame: pd.DataFrame,
    config: Phase2Config,
    test_start: pd.Timestamp,
    *,
    data_version: str,
    manifest: DatasetManifest | None = None,
    output: Path | None = None,
) -> dict[str, pd.DataFrame]:
    empirical = manifest is not None
    data = _development(frame, test_start)
    kinds = {"index"} if manifest and manifest.target == "epex_id1_15m" else {"transaction"}
    if not empirical:
        kinds = {"synthetic_test"}
    if not data["data_kind"].isin(kinds).all() or (output is not None and not empirical):
        raise LicensedDataRequiredError(
            "run artifacts require verified continuous intraday provenance"
        )
    X = build_expert_features(data)
    if empirical and (X[ID_PRICE].notna().sum() == 0):
        raise DataContractError("empirical comparisons need observable comparable intraday prices")
    all_predictions, all_outcomes, all_shap, all_interactions = [], [], [], []
    permutation, ablations, variant_forecasts, folds = [], [], [], []
    static = None
    for number, (fold, train, fit, calibrate, outer) in enumerate(_split(data, config, test_start)):
        fold_dir = output / "models" / f"fold_{number:03}" if output is not None else None
        models, choices, rtrain, preds, metadata, static = _forecast_fold(
            X, train, fit, calibrate, outer, config, fold_dir, static
        )
        identity = outer[[ISSUE, "delivery_start", "delivery_end"]].join(X[list(MARKET_OVERVIEW)])
        identity["forecast_id"] = "DE_LU/" + outer[ISSUE].dt.strftime("%Y%m%dT%H%M%SZ")
        identity["forecast_horizon_minutes"] = 60
        identity["model_version"] = config.model_version
        identity["model_fitted_at"] = fold.train_end
        identity["data_version"] = data_version
        identity["fold"] = number
        all_predictions.append(identity.join(preds))
        outcomes = outer[[OBSERVED, TARGET]].rename(columns={TARGET: ACTUAL})
        outcomes["forecast_id"] = identity["forecast_id"]
        outcomes["extreme_low"], outcomes["extreme_high"] = train[TARGET].quantile([0.05, 0.95])
        all_outcomes.append(outcomes)
        validation = outer.dropna(subset=[TARGET])
        xv, yv = X.loc[validation.index], validation[TARGET]
        for expert in EXPERTS:
            model = models[expert]
            shap, interactions = shap_tables(
                model, xv, identity["forecast_id"], config.training.explain_rows
            )
            all_shap.append(shap)
            all_interactions.append(interactions)
            permutation.extend(
                {"fold": number, **row}
                for row in grouped_permutation(
                    model, xv, yv, config.training.permutation_block_rows, config.training.seed
                )
            )
            if config.training.ablations:
                for label, features, alpha in variants(expert, choices[expert]):
                    fitted = fit_choice(
                        expert,
                        choices[expert],
                        X.loc[train.index],
                        train[TARGET],
                        rtrain,
                        config.training,
                        alpha=alpha,
                        features=features,
                    )
                    variant = pd.Series(fitted.predict(X.loc[outer.index]), index=outer.index)
                    pred = variant.loc[xv.index]
                    variant_forecasts.append(
                        pd.DataFrame(
                            {
                                "forecast_id": identity["forecast_id"],
                                "expert": expert,
                                "variant": label,
                                "prediction": variant,
                            }
                        )
                    )
                    ablations.append(
                        pd.DataFrame(
                            {
                                "forecast_id": identity.loc[xv.index, "forecast_id"],
                                "fold": number,
                                "expert": expert,
                                "variant": label,
                                "alpha": alpha,
                                "prediction": pred,
                                "absolute_error": np.abs(pred - yv),
                            }
                        )
                    )
        folds.append(
            {
                "fold": number,
                "train_end": fold.train_end.isoformat(),
                "validation_start": fold.validation_start.isoformat(),
                "validation_end": fold.validation_end.isoformat(),
                "train_labels": len(train),
                "inner_train_labels": len(fit),
                "inner_validation_labels": len(calibrate),
                "outer_labels": len(validation),
                **metadata,
            }
        )
    if not all_predictions:
        raise DataContractError("no complete development folds with enough observable labels")
    issued = pd.concat(all_predictions, ignore_index=True)
    outcomes = pd.concat(all_outcomes, ignore_index=True)
    joined = issued.merge(outcomes, on="forecast_id", validate="one_to_one")
    hindsight = oracle(joined)
    joined = joined.merge(
        hindsight[["forecast_id", "oracle_prediction", "oracle_expert"]],
        on="forecast_id",
        how="left",
        validate="one_to_one",
    )
    fc, rc, wins = diversity(joined)
    metric_table = evaluate(
        joined,
        [*EXPERT_PREDICTIONS, *BASELINES, "oracle_prediction"],
        config.training.relevance_cutoff,
        config.training.seed,
        config.training.bootstrap_draws,
    )
    oracle_gain = (hindsight["best_static_prediction"] - hindsight[ACTUAL]).abs() - (
        hindsight["oracle_prediction"] - hindsight[ACTUAL]
    ).abs()
    oracle_wins = []
    for key, subset in slices(joined, config.training.relevance_cutoff):
        counts = subset["oracle_expert"].value_counts()
        oracle_wins.extend(
            {"slice": key, "expert": e, "count": int(counts.get(e, 0)), "n": int(counts.sum())}
            for e in EXPERTS
        )
    shap = pd.concat(all_shap, ignore_index=True)
    shap_summary = []
    if not shap.empty:
        for key, subset in slices(joined, config.training.relevance_cutoff):
            selected = shap.loc[shap["forecast_id"].isin(subset["forecast_id"])].copy()
            selected["absolute_shap"] = selected["shap"].abs()
            summary = selected.groupby(["expert", "group", "feature"]).agg(
                n=("shap", "size"),
                mean_absolute_shap=("absolute_shap", "mean"),
                median_shap=("shap", "median"),
                q10_shap=("shap", lambda x: x.quantile(0.1)),
                q90_shap=("shap", lambda x: x.quantile(0.9)),
            )
            shap_summary.append(summary.reset_index().assign(slice=key))
    tables = {
        "validation_predictions": issued,
        "validation_outcomes": outcomes,
        "validation_joined": joined,
        "metrics": metric_table,
        "forecast_correlation": fc.rename_axis("model").reset_index(),
        "residual_correlation": rc.rename_axis("model").reset_index(),
        "pairwise_wins": wins,
        "oracle_wins": pd.DataFrame(oracle_wins),
        "permutation": pd.DataFrame(permutation),
        "oracle_gap": pd.DataFrame(
            [
                {
                    "n": len(oracle_gain),
                    "mae_improvement": oracle_gain.mean(),
                    "static_expert": static,
                }
            ]
        ),
        "ablations": pd.concat(ablations, ignore_index=True) if ablations else pd.DataFrame(),
        "validation_prediction_variants": (
            pd.concat(variant_forecasts, ignore_index=True)
            if variant_forecasts
            else pd.DataFrame(
                columns=["forecast_id", "expert", "variant", "prediction"],
            )
        ),
        "shap": shap,
        "shap_summary": pd.concat(shap_summary, ignore_index=True)
        if shap_summary
        else pd.DataFrame(),
        "shap_interactions": pd.concat(all_interactions, ignore_index=True),
    }
    if output is not None and manifest is not None:
        for name, table in tables.items():
            table.to_parquet(output / f"{name}.parquet", index=False)
        metadata = {
            "dataset": manifest.model_dump(),
            "reserved_test_start": test_start.isoformat(),
            "config": config.model_dump(),
            "folds": folds,
            "python": platform.python_version(),
            "xgboost": xgboost.__version__,
        }
        (output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return tables
