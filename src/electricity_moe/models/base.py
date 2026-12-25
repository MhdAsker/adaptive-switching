"""Common XGBoost forecast interface and native TreeSHAP explanations."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import ClassVar

import numpy as np
import pandas as pd
import xgboost as xgb

from electricity_moe.data.errors import DataContractError
from electricity_moe.features.expert_inputs import CONTROL, FULL, GROUPS

OBJECTIVES = ("reg:absoluteerror", "reg:pseudohubererror", "reg:squarederror")


def feature_columns(expert: str, mode: str = "combined") -> tuple[str, ...]:
    if mode == "full" or (mode == "combined" and expert in {"interaction", "full_xgboost"}):
        return FULL
    if mode == "controls":
        return CONTROL
    if mode == "specialist":
        return tuple(c for c in GROUPS[expert] if c not in CONTROL)
    if mode != "combined":
        raise DataContractError(f"unknown feature mode {mode}")
    return tuple(dict.fromkeys((*CONTROL, *GROUPS[expert])))


class BaseExpert:
    name: ClassVar[str] = "full_xgboost"

    def __init__(
        self,
        *,
        features: tuple[str, ...] | None = None,
        objective: str = OBJECTIVES[0],
        params: dict | None = None,
        seed: int = 0,
        patience: int = 20,
    ) -> None:
        self.features = features if features is not None else feature_columns(self.name)
        if not self.features or len(self.features) != len(set(self.features)):
            raise DataContractError("model feature schema must be nonempty and unique")
        if set(self.features) - set(FULL) or objective not in OBJECTIVES or patience < 1:
            raise DataContractError("invalid feature schema, objective, or early-stopping patience")
        self.objective, self.params, self.seed, self.patience = (
            objective,
            params or {},
            seed,
            patience,
        )
        self.model: xgb.XGBRegressor | None = None
        self.fit_seconds = 0.0
        self.predict_seconds = 0.0
        self.rounds = 0

    def matrix(self, X: pd.DataFrame) -> pd.DataFrame:
        if not X.columns.is_unique or set(self.features) - set(X.columns):
            raise DataContractError("input does not match the model feature schema")
        selected = X.loc[:, list(self.features)]
        if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in selected.dtypes):
            raise DataContractError("model features must be numeric")
        if np.isinf(selected.to_numpy(dtype=float, na_value=np.nan)).any():
            raise DataContractError("infinite model feature")
        return selected.astype(float)

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: pd.Series | None = None,
        *,
        validation: tuple[pd.DataFrame, pd.Series] | None = None,
    ) -> BaseExpert:
        _check_labels(X, y)
        if sample_weight is not None and (
            not X.index.equals(sample_weight.index)
            or not np.isfinite(sample_weight).all()
            or (sample_weight <= 0).any()
        ):
            raise DataContractError("sample weights must be positive, finite, and aligned")
        params = dict(self.params)
        params.setdefault("n_estimators", 300)
        params.update(
            objective=self.objective,
            random_state=self.seed,
            n_jobs=1,
            tree_method="hist",
            eval_metric="mae",
            base_score=float(y.median()),
            early_stopping_rounds=self.patience if validation is not None else None,
        )
        if self.objective == "reg:pseudohubererror":
            params["huber_slope"] = max(float(y.quantile(0.75) - y.quantile(0.25)), 1.0)
        eval_set = None
        if validation is not None:
            val_x, val_y = validation
            _check_labels(val_x, val_y)
            eval_set = [(self.matrix(val_x), val_y)]
        model = xgb.XGBRegressor(**params)
        start = perf_counter()
        model.fit(self.matrix(X), y, sample_weight=sample_weight, eval_set=eval_set, verbose=False)
        self.fit_seconds = perf_counter() - start
        self.rounds = model.best_iteration + 1 if validation is not None else params["n_estimators"]
        self.model = model
        return self

    def _fitted(self) -> xgb.XGBRegressor:
        if self.model is None:
            raise DataContractError("fit or load the expert before inference")
        return self.model

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        start = perf_counter()
        result = self._fitted().predict(self.matrix(X), iteration_range=(0, self.rounds))
        self.predict_seconds = perf_counter() - start
        return result

    def explain(self, X: pd.DataFrame, *, interactions: bool = False) -> np.ndarray:
        data = xgb.DMatrix(self.matrix(X), nthread=1)
        return (
            self._fitted()
            .get_booster()
            .predict(
                data,
                pred_contribs=not interactions,
                pred_interactions=interactions,
                iteration_range=(0, self.rounds),
            )
        )

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self._fitted().save_model(path / "model.ubj")
        metadata = {
            "expert": self.name,
            "features": self.features,
            "objective": self.objective,
            "params": self.params,
            "seed": self.seed,
            "patience": self.patience,
            "rounds": self.rounds,
            "fit_seconds": self.fit_seconds,
            "predict_seconds": self.predict_seconds,
            "xgboost_version": xgb.__version__,
        }
        (path / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> BaseExpert:
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        if metadata["expert"] != cls.name:
            raise DataContractError("artifact expert does not match the loader")
        expert = cls(
            features=tuple(metadata["features"]),
            objective=metadata["objective"],
            params=metadata["params"],
            seed=metadata["seed"],
            patience=metadata["patience"],
        )
        expert.model = xgb.XGBRegressor(n_jobs=1)
        expert.model.load_model(path / "model.ubj")
        expert.rounds = metadata["rounds"]
        expert.fit_seconds = metadata["fit_seconds"]
        expert.predict_seconds = metadata["predict_seconds"]
        return expert


def _check_labels(X: pd.DataFrame, y: pd.Series) -> None:
    if X.empty or not X.index.equals(y.index) or not np.isfinite(y).all():
        raise DataContractError("training requires nonempty, finite, aligned labels")
