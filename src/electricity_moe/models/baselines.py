"""Competitive static baselines on the expert validation sample."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from electricity_moe.features.expert_inputs import DA_PRICE, FULL, ID_PRICE


def reference_predictions(X: pd.DataFrame) -> pd.DataFrame:
    return X[[ID_PRICE, DA_PRICE]].rename(
        columns={ID_PRICE: "persistence_prediction", DA_PRICE: "day_ahead_prediction"}
    )


def ridge_baseline(
    X: pd.DataFrame,
    y: pd.Series,
    inner_train: pd.Index,
    inner_validation: pd.Index,
    budget: int,
):
    features = list(FULL)
    candidates = []
    for alpha in np.geomspace(0.01, 1000, budget):
        model = make_pipeline(
            SimpleImputer(keep_empty_features=True, add_indicator=True),
            StandardScaler(),
            Ridge(alpha=float(alpha)),
        )
        model.fit(X.loc[inner_train, features], y.loc[inner_train])
        error = np.abs(model.predict(X.loc[inner_validation, features]) - y.loc[inner_validation])
        candidates.append((float(error.mean()), float(alpha)))
    loss, alpha = min(candidates)
    model = make_pipeline(
        SimpleImputer(keep_empty_features=True, add_indicator=True),
        StandardScaler(),
        Ridge(alpha=alpha),
    )
    return model.fit(X[features], y), {"alpha": alpha, "inner_mae": loss}
