"""Typed issuance and feedback events ordered by availability."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from itertools import groupby
from math import isfinite

from pydantic import AwareDatetime, BaseModel, field_validator, model_validator

from electricity_moe.models.sample_weighting import EXPERT_NAMES

FEATURE_COUNT = len(EXPERT_NAMES)


class Event(BaseModel, frozen=True, extra="forbid"):
    forecast_id: str
    at: AwareDatetime

    @field_validator("at")
    @classmethod
    def utc(cls, value: datetime) -> datetime:
        return value.astimezone(UTC)


class ForecastEvent(Event):
    delivery_start: AwareDatetime
    delivery_end: AwareDatetime
    predictions: tuple[float | None, ...]
    relevance: tuple[float | None, ...]
    reference: float | None = None
    model_version: str
    stream_id: str = "DE_LU_15m"
    target_window_end: AwareDatetime | None = None

    @model_validator(mode="after")
    def validate_contract(self) -> ForecastEvent:
        if not self.forecast_id or not self.model_version or not self.stream_id:
            raise ValueError("forecast ID, stream, and model version must be nonempty")
        if not self.at < self.delivery_start < self.delivery_end:
            raise ValueError("invalid issuance or delivery interval")
        if self.target_window_end is not None and not self.at < self.target_window_end:
            raise ValueError("target window must complete after issuance")
        if len(self.predictions) != FEATURE_COUNT or len(self.relevance) != FEATURE_COUNT:
            raise ValueError("expected five predictions and relevance values")
        for value in (*self.predictions, self.reference):
            if value is not None and not isfinite(value):
                raise ValueError("nonfinite prediction or reference")
        if any(value is not None and not 0 <= value <= 1 for value in self.relevance):
            raise ValueError("relevance outside [0,1]")
        return self

    @property
    def horizon_minutes(self) -> float:
        return (self.delivery_start - self.at) / timedelta(minutes=1)

    @property
    def earliest_feedback(self) -> datetime:
        if self.target_window_end is not None:
            return self.target_window_end
        if self.horizon_minutes == 60 and self.stream_id == "DE_LU_15m":
            return self.delivery_start - timedelta(minutes=30)
        return self.at


class OutcomeEvent(Event):
    actual: float | None

    @field_validator("actual")
    @classmethod
    def finite(cls, value: float | None) -> float | None:
        if value is not None and not isfinite(value):
            raise ValueError("nonfinite outcome")
        return value


def event_batches(events: Iterable[ForecastEvent | OutcomeEvent]):
    """Sort irregular replay input and group simultaneous events."""
    ordered = sorted(events, key=lambda e: (e.at, isinstance(e, ForecastEvent), e.forecast_id))
    for at, batch in groupby(ordered, key=lambda e: e.at):
        yield at, tuple(batch)
