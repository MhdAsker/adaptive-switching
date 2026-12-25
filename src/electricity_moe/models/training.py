"""Nested chronological tuning and common-budget expert training."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from electricity_moe.features.expert_inputs import CONTROL, FULL, GROUPS
from electricity_moe.models.base import OBJECTIVES, BaseExpert, feature_columns
from electricity_moe.models.interaction_expert import InteractionExpert
from electricity_moe.models.momentum_expert import MomentumExpert
from electricity_moe.models.sample_weighting import STRENGTHS, sample_weights
from electricity_moe.models.scarcity_expert import ScarcityExpert
from electricity_moe.models.solar_expert import SolarExpert
from electricity_moe.models.wind_expert import WindExpert

EXPERTS = {
    cls.name: cls
    for cls in (WindExpert, SolarExpert, ScarcityExpert, MomentumExpert, InteractionExpert)
}


class TrainingConfig(BaseModel, extra="forbid"):
    seed: int = 20261225
    tuning_trials: int = Field(default=4, ge=1)
    max_estimators: int = Field(default=400, ge=1)
    early_stopping_rounds: int = Field(default=25, ge=1)
    bootstrap_draws: int = Field(default=300, ge=10)
    relevance_cutoff: float = Field(default=0.5, gt=0, le=1)
    min_train_labels: int = Field(default=96, ge=2)
    ablations: bool = True
    explain_rows: int = Field(default=256, ge=0)
    permutation_block_rows: int = Field(default=96, ge=2)


@dataclass(frozen=True)
class Choice:
    objective: str
    params: dict
    rounds: int
    alpha: float
    mae: float
    seconds: float


def candidate_params(config: TrainingConfig) -> list[dict]:
    rng = np.random.default_rng(config.seed)
    default = {
        "max_depth": 5,
        "learning_rate": 0.05,
        "min_child_weight": 5,
        "subsample": 0.85,
        "colsample_bytree": 0.9,
        "reg_alpha": 0.05,
        "reg_lambda": 3.0,
        "gamma": 0.0,
        "n_estimators": config.max_estimators,
    }
    return [
        default,
        *[
            {
                "max_depth": int(rng.integers(2, 9)),
                "learning_rate": float(rng.choice([0.025, 0.05, 0.1, 0.2])),
                "min_child_weight": int(rng.choice([1, 3, 5, 12])),
                "subsample": float(rng.choice([0.65, 0.8, 1.0])),
                "colsample_bytree": float(rng.choice([0.65, 0.8, 1.0])),
                "reg_alpha": float(rng.choice([0, 0.05, 0.5, 2.0])),
                "reg_lambda": float(rng.choice([0.5, 1.0, 5.0, 25.0])),
                "gamma": float(rng.choice([0, 0.1, 1.0])),
                "n_estimators": int(
                    rng.integers(max(1, config.max_estimators // 2), config.max_estimators + 1)
                ),
            }
            for _ in range(config.tuning_trials - 1)
        ],
    ]


@dataclass
class InnerData:
    X: pd.DataFrame
    y: pd.Series
    validation: tuple[pd.DataFrame, pd.Series]
    relevance: pd.DataFrame


def tune(
    expert: str,
    data: InnerData,
    config: TrainingConfig,
    objectives: tuple[str, ...] = OBJECTIVES,
) -> tuple[Choice, list[Choice]]:
    cls = EXPERTS.get(expert, BaseExpert)
    candidates = []
    Xv, yv = data.validation
    strengths = STRENGTHS if expert in EXPERTS else (0.0,)
    for objective, params, alpha in product(objectives, candidate_params(config), strengths):
        model = cls(
            objective=objective,
            params=params,
            seed=config.seed,
            patience=config.early_stopping_rounds,
        )
        weight = sample_weights(data.relevance[expert], alpha) if alpha else None
        model.fit(data.X, data.y, weight, validation=data.validation)
        mae = float(np.abs(model.predict(Xv) - yv).mean())
        candidates.append(Choice(objective, params, model.rounds, alpha, mae, model.fit_seconds))
    return min(candidates, key=lambda x: x.mae), candidates


def fit_choice(
    expert: str,
    choice: Choice,
    X: pd.DataFrame,
    y: pd.Series,
    relevance: pd.DataFrame,
    config: TrainingConfig,
    *,
    alpha: float | None = None,
    features: tuple[str, ...] | None = None,
) -> BaseExpert:
    strength = choice.alpha if alpha is None else alpha
    weights = sample_weights(relevance[expert], strength) if strength else None
    cls = EXPERTS.get(expert, BaseExpert)
    return cls(
        features=features,
        objective=choice.objective,
        seed=config.seed,
        params={**choice.params, "n_estimators": choice.rounds},
    ).fit(X, y, weights)


def variants(expert: str, choice: Choice):
    features = feature_columns(expert)
    for alpha in STRENGTHS:
        yield f"alpha_{alpha:g}", features, alpha
    yield "controls_only", CONTROL, 0.0
    yield "specialist_only", feature_columns(expert, "specialist"), 0.0
    yield "specialist_weighted", feature_columns(expert, "specialist"), choice.alpha
    yield "full_unweighted", FULL, 0.0
    yield "weighting_only_full", FULL, choice.alpha
    if expert == "interaction":
        overlap = {
            "wind": {
                "residual_load_mw",
                "residual_load_ramp_mw",
                "supply_margin_mw",
                "residual_x_conventional",
            },
            "solar": {
                "residual_load_mw",
                "residual_load_ramp_mw",
                "supply_margin_mw",
                "residual_x_conventional",
            },
            "scarcity": {
                "wind_penetration",
                "solar_penetration",
                "wind_residual_mw",
                "solar_residual_mw",
                "solar_x_load",
            },
            "momentum": set(),
        }
        for group, extra in overlap.items():
            remove = set(GROUPS[group]) | set(GROUPS["interaction"]) | extra
            yield f"drop_{group}", tuple(c for c in FULL if c not in remove), 0.0
