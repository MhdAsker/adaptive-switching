"""Fit point experts only at declared boundaries using frozen development choices."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from electricity_moe.backtesting.phase2 import MARKET_OVERVIEW, OBSERVED, TARGET, _development
from electricity_moe.backtesting.walk_forward import _boundary
from electricity_moe.data.errors import DataContractError, FutureInformationError
from electricity_moe.features.expert_inputs import FULL, ISSUE, build_expert_features
from electricity_moe.models.baselines import reference_predictions
from electricity_moe.models.sample_weighting import RegimeRelevance
from electricity_moe.models.training import EXPERTS, Choice, TrainingConfig, fit_choice


def scheduled_predictions(
    snapshots: pd.DataFrame,
    phase2_run: dict,
    *,
    cutoffs: list[datetime],
    end: datetime,
    recipe_cutoff: datetime,
    data_version: str,
    rolling_days: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return separate issuance/outcome tables. A single cutoff fixes experts for the segment."""
    end, frozen = _boundary(end), _boundary(recipe_cutoff)
    starts = [_boundary(t) for t in cutoffs]
    if not starts or starts != sorted(set(starts)) or starts[-1] >= end:
        raise DataContractError("provide ordered unique fit cutoffs before end")
    if frozen > starts[0]:
        raise FutureInformationError("recipe selection must precede the first model fit")
    if rolling_days is not None and rolling_days < 1:
        raise DataContractError("rolling training duration must be positive")
    candidates = [f for f in phase2_run["folds"] if _boundary(f["validation_end"]) <= frozen]
    if not candidates:
        raise DataContractError("no finished Phase 2 validation fold before recipe cutoff")
    recipe = max(candidates, key=lambda x: _boundary(x["validation_end"]))
    if _boundary(recipe["train_end"]) >= frozen:
        raise FutureInformationError("recipe fit cutoff must precede the recipe freeze")
    settings = TrainingConfig.model_validate(phase2_run["config"]["training"])
    data = _development(snapshots, end)
    matrix = build_expert_features(data)
    rows, outcomes = [], []
    for fold, (cutoff, next_cutoff) in enumerate(zip(starts, [*starts[1:], end], strict=True)):
        test = data.loc[(data[ISSUE] >= cutoff) & (data[ISSUE] < next_cutoff)]
        if test.empty:
            continue
        eligible = (data[ISSUE] < cutoff) & (data[OBSERVED] <= cutoff) & data[TARGET].notna()
        if rolling_days is not None:
            eligible &= data[ISSUE] >= cutoff - pd.Timedelta(days=rolling_days)
        train = data.loc[eligible]
        if len(train) < settings.min_train_labels:
            raise DataContractError(f"insufficient eligible training labels at {cutoff}")
        xtrain, ytrain = matrix.loc[train.index], train[TARGET]
        xv = matrix.loc[test.index]
        relevance = RegimeRelevance().fit(xtrain)
        fitted_relevance = relevance.transform(xtrain)
        result = test[[ISSUE, "delivery_start", "delivery_end"]].join(reference_predictions(xv))
        result = result.join(xv[list(MARKET_OVERVIEW)])
        for name in (*EXPERTS, "full_xgboost"):
            choice = Choice(**recipe["choices"][name])
            estimator = fit_choice(name, choice, xtrain, ytrain, fitted_relevance, settings)
            result[f"{name}_prediction"] = estimator.predict(xv)
        ridge = make_pipeline(
            SimpleImputer(keep_empty_features=True, add_indicator=True),
            StandardScaler(),
            Ridge(alpha=recipe["ridge"]["alpha"]),
        )
        ridge.fit(xtrain[list(FULL)], ytrain)
        result["linear_prediction"] = ridge.predict(xv[list(FULL)])
        result = result.join(relevance.transform(xv).add_suffix("_relevance"))
        result["forecast_id"] = "DE_LU/" + test[ISSUE].dt.strftime("%Y%m%dT%H%M%SZ")
        result["target_window_end"] = test["delivery_start"] - pd.Timedelta(minutes=30)
        result["model_version"] = f"{phase2_run['config']['model_version']}@{cutoff.isoformat()}"
        result["data_version"] = data_version
        result["model_fitted_at"] = cutoff
        result["fold"] = fold
        result["model_recipe_cutoff"] = frozen
        result["high_residual_load"] = xv["residual_load_mw"] >= xtrain[
            "residual_load_mw"
        ].quantile(0.8)
        released = test.loc[test[OBSERVED] < end, [OBSERVED, TARGET]].rename(
            columns={TARGET: "actual_price"}
        )
        released["forecast_id"] = result.loc[released.index, "forecast_id"]
        released["extreme_low"], released["extreme_high"] = np.quantile(ytrain, [0.05, 0.95])
        rows.append(result)
        outcomes.append(released)
    if not rows:
        raise DataContractError("fit schedule did not produce forecasts")
    return pd.concat(rows, ignore_index=True), pd.concat(outcomes, ignore_index=True)
