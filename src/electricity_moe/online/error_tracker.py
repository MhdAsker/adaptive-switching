"""Observable expert errors and count/time memory."""

from __future__ import annotations

from bisect import bisect_left
from datetime import datetime, timedelta
from math import expm1, sqrt
from statistics import median

from pydantic import AwareDatetime, BaseModel, Field

from electricity_moe.online.event_queue import FEATURE_COUNT, ForecastEvent, OutcomeEvent


class ErrorRecord(BaseModel, frozen=True):
    at: AwareDatetime
    error: float
    direction_correct: bool | None = None


class ExpertHistory(BaseModel):
    records: list[ErrorRecord] = Field(default_factory=list)
    ewma: float | None = None
    total: int = 0


class ErrorTracker(BaseModel):
    histories: list[ExpertHistory] = Field(
        default_factory=lambda: [ExpertHistory() for _ in range(FEATURE_COUNT)]
    )

    def update(
        self,
        forecasts: list[tuple[ForecastEvent, OutcomeEvent]],
        *,
        alpha: float,
        tau_hours: float | None,
        max_count: int,
    ) -> None:
        for k, history in enumerate(self.histories):
            batch = []
            for forecast, outcome in forecasts:
                predicted = forecast.predictions[k]
                if outcome.actual is None or predicted is None:
                    continue
                ref = forecast.reference
                direction = (
                    None if ref is None else (_sign(predicted - ref) == _sign(outcome.actual - ref))
                )
                batch.append(
                    ErrorRecord(
                        at=outcome.at, error=outcome.actual - predicted, direction_correct=direction
                    )
                )
            if not batch:
                continue
            gain = alpha
            if tau_hours is not None and history.records:
                hours = (batch[0].at - history.records[-1].at) / timedelta(hours=1)
                gain = -expm1(-hours / tau_hours)
            new_loss = sum(abs(r.error) for r in batch) / len(batch)
            history.ewma = (
                new_loss
                if history.ewma is None
                else (history.ewma + gain * (new_loss - history.ewma))
            )
            history.records = (history.records + batch)[-max_count:]
            history.total += len(batch)

    def snapshot(self, at: datetime, hours: float | None, count: int | None) -> list[dict]:
        result = []
        for history in self.histories:
            records = _recent(history.records, at, hours, count)
            n = len(records)
            directions = [r.direction_correct for r in records if r.direction_correct is not None]
            last = history.records[-1] if history.records else None
            result.append(
                {
                    "count": n,
                    "total": history.total,
                    "last_absolute_error": None if last is None else abs(last.error),
                    "last_squared_error": None if last is None else last.error**2,
                    "last_signed_error": None if last is None else last.error,
                    "mae": sum(abs(r.error) for r in records) / n if n else None,
                    "rmse": sqrt(sum(r.error**2 for r in records) / n) if n else None,
                    "signed_error": sum(r.error for r in records) / n if n else None,
                    "ewma": history.ewma,
                    "directional_accuracy": sum(directions) / len(directions)
                    if directions
                    else None,
                    "age_minutes": (at - last.at) / timedelta(minutes=1) if last else None,
                }
            )
        return result

    def scale(self, at: datetime, hours: float | None, count: int | None, fallback: float) -> float:
        errors = [
            abs(r.error) for h in self.histories for r in _recent(h.records, at, hours, count)
        ]
        return max(1.0, median(errors) if errors else fallback)


def _sign(x: float) -> int:
    return (x > 0) - (x < 0)


def _recent(records, at, hours, count):
    start = max(0, len(records) - count) if count is not None else 0
    if hours is not None:
        start = bisect_left(records, at - timedelta(hours=hours), lo=start, key=lambda x: x.at)
    return records[start:]
