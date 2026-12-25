"""Serializable engine settings, historical priors, and live state."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from statistics import median
from typing import Literal
from zoneinfo import ZoneInfo

import numpy as np
from pydantic import AwareDatetime, BaseModel, Field

from electricity_moe.online.drift_detection import DriftState
from electricity_moe.online.error_tracker import ErrorTracker
from electricity_moe.online.event_queue import FEATURE_COUNT, ForecastEvent, OutcomeEvent

UNIFORM = (1.0 / FEATURE_COUNT,) * FEATURE_COUNT
MARKET_TZ = ZoneInfo("Europe/Berlin")


class OnlineConfig(BaseModel, frozen=True, extra="forbid"):
    window_hours: float | None = Field(default=24, gt=0, allow_inf_nan=False)
    window_count: int | None = Field(default=None, ge=1)
    history_cap: int = Field(default=20000, ge=1)
    ewma_alpha: float = Field(default=0.15, gt=0, le=1)
    ewma_tau_hours: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    loss: Literal["rolling", "ewma"] = "rolling"
    recent_error: bool = True
    prior: Literal["uniform", "best", "conditional"] = "conditional"
    prior_strength: float = Field(default=16, ge=0, allow_inf_nan=False)
    daily_reset: bool = False
    performance: float = Field(default=1, ge=0, allow_inf_nan=False)
    fundamental: float = Field(default=1, ge=0, allow_inf_nan=False)
    gate_temperature: float = Field(default=0.5, gt=0, allow_inf_nan=False)
    penalty: float = Field(default=0.05, ge=0, allow_inf_nan=False)
    hysteresis: float = Field(default=0.05, ge=0, allow_inf_nan=False)
    holding_minutes: int = Field(default=15, ge=0)
    weight_temperature: float = Field(default=0.5, gt=0, allow_inf_nan=False)
    smoothing: float = Field(default=0.5, gt=0, le=1)
    floor: float = Field(default=0.02, ge=0, lt=0.2)
    soft_method: Literal["score", "hedge"] = "score"
    learning_rate: float = Field(default=0.15, gt=0, allow_inf_nan=False)
    fixed_share: float = Field(default=0.03, ge=0, le=1)
    drift_response: bool = False
    drift_threshold: float = Field(default=8, gt=0, allow_inf_nan=False)
    drift_slack: float = Field(default=0.25, ge=0, allow_inf_nan=False)
    drift_warmup: int = Field(default=24, ge=2)
    drift_hours: float = Field(default=3, gt=0, allow_inf_nan=False)


def buckets(forecast: ForecastEvent) -> list[str]:
    local = forecast.delivery_start.astimezone(MARKET_TZ)
    return [
        f"hour:{local.hour}",
        f"weekday:{local.weekday()}",
        f"season:{local.month % 12 // 3}",
        *(f"regime:{k}" for k, r in enumerate(forecast.relevance) if r is not None and r >= 0.5),
    ]


class Prior(BaseModel):
    available_before: AwareDatetime | None = None
    scale: float = 1.0
    global_loss: tuple[float, ...] = (1.0,) * FEATURE_COUNT
    conditional: dict[str, tuple[float, ...]] = Field(default_factory=dict)

    @classmethod
    def fit(
        cls,
        pairs: Iterable[tuple[ForecastEvent, OutcomeEvent]],
        cutoff: datetime,
    ) -> Prior:
        samples: dict[str, list[list[float]]] = {}
        all_errors = []
        seen = set()
        for issued, outcome in pairs:
            if outcome.at >= cutoff or outcome.actual is None:
                continue
            if (
                outcome.at <= issued.at
                or issued.forecast_id != outcome.forecast_id
                or issued.forecast_id in seen
            ):
                raise ValueError("invalid or duplicate prior feedback")
            seen.add(issued.forecast_id)
            for k, prediction in enumerate(issued.predictions):
                if prediction is None:
                    continue
                loss = abs(outcome.actual - prediction)
                all_errors.append(loss)
                for key in ["global", *buckets(issued)]:
                    samples.setdefault(key, [[] for _ in range(FEATURE_COUNT)])[k].append(loss)
        scale = max(1.0, median(all_errors)) if all_errors else 1.0
        baseline = tuple(
            sum(values) / len(values) if values else scale
            for values in samples.pop("global", [[] for _ in range(FEATURE_COUNT)])
        )
        conditional = {
            key: tuple(
                (sum(v) + 10 * b) / (len(v) + 10) for v, b in zip(values, baseline, strict=True)
            )
            for key, values in samples.items()
        }
        return cls(
            available_before=cutoff, scale=scale, global_loss=baseline, conditional=conditional
        )

    def losses(self, forecast: ForecastEvent, mode: str) -> np.ndarray:
        base = np.array(self.global_loss)
        if mode == "uniform":
            return np.full(FEATURE_COUNT, self.scale)
        if mode == "best":
            result = np.full(FEATURE_COUNT, base.mean())
            result[int(base.argmin())] = base.min()
            return result
        rows = [self.conditional[key] for key in buckets(forecast) if key in self.conditional]
        return np.mean([self.global_loss, *rows], axis=0)


class SwitchState(BaseModel):
    incumbent: int | None = None
    since: AwareDatetime | None = None
    weights: tuple[float, ...] | None = None


class EngineState(BaseModel):
    clock: AwareDatetime | None = None
    day: str | None = None
    tracker: ErrorTracker = Field(default_factory=ErrorTracker)
    drift: DriftState = Field(default_factory=DriftState)
    hedge: tuple[float, ...] = UNIFORM
    pending: dict[str, ForecastEvent] = Field(default_factory=dict)
    resolved: set[str] = Field(default_factory=set)
    streams: dict[str, SwitchState] = Field(default_factory=dict)
