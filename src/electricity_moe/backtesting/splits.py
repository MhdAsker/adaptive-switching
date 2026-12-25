"""Purged chronological split utilities."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd

from electricity_moe.data.errors import DataContractError
from electricity_moe.data.time import to_utc


@dataclass(frozen=True)
class TemporalFold:
    train: np.ndarray
    validation: np.ndarray
    train_end: pd.Timestamp
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp


class PurgedWalkForwardSplit:
    """Expanding or rolling walk-forward folds with label-observability purging."""

    def __init__(
        self,
        *,
        initial_train: timedelta,
        validation: timedelta,
        step: timedelta,
        purge: timedelta = timedelta(0),
        mode: str = "expanding",
        rolling_train: timedelta | None = None,
    ) -> None:
        if min(initial_train, validation, step) <= timedelta(0):
            raise DataContractError("train, validation, and step durations must be positive")
        if purge < timedelta(0):
            raise DataContractError("purge cannot be negative")
        if mode not in {"expanding", "rolling"}:
            raise DataContractError("mode must be expanding or rolling")
        if mode == "rolling" and rolling_train is None:
            raise DataContractError("rolling mode requires rolling_train")
        self.initial_train = initial_train
        self.validation = validation
        self.step = step
        self.purge = purge
        self.mode = mode
        self.rolling_train = rolling_train

    def split(
        self,
        frame: pd.DataFrame,
        *,
        issue_column: str = "forecast_issued_at",
        label_available_column: str = "target_observed_at",
        coverage_end: pd.Timestamp | None = None,
    ) -> Iterator[TemporalFold]:
        issue = to_utc(frame[issue_column])
        label_available = to_utc(frame[label_available_column])
        if not issue.is_monotonic_increasing:
            raise DataContractError("rows must be sorted chronologically")
        origin = issue.min()
        train_end = origin + self.initial_train
        final_time = (
            coverage_end
            if coverage_end is not None
            else (issue.max() + pd.Timedelta(microseconds=1))
        )
        while train_end + self.purge + self.validation <= final_time:
            validation_start = train_end + self.purge
            validation_end = validation_start + self.validation
            if self.mode == "rolling":
                assert self.rolling_train is not None
                train_start = train_end - self.rolling_train
            else:
                train_start = origin
            train_mask = (
                (issue >= train_start) & (issue < train_end) & (label_available <= train_end)
            )
            validation_mask = (issue >= validation_start) & (issue < validation_end)
            train_indices = np.flatnonzero(train_mask.to_numpy())
            validation_indices = np.flatnonzero(validation_mask.to_numpy())
            if len(train_indices) and len(validation_indices):
                yield TemporalFold(
                    train_indices,
                    validation_indices,
                    pd.Timestamp(train_end),
                    pd.Timestamp(validation_start),
                    pd.Timestamp(validation_end),
                )
            train_end += self.step


def final_holdout_split(
    frame: pd.DataFrame,
    *,
    test_start: pd.Timestamp,
    issue_column: str = "forecast_issued_at",
    label_available_column: str = "target_observed_at",
) -> tuple[np.ndarray, np.ndarray]:
    issue = to_utc(frame[issue_column])
    label_available = to_utc(frame[label_available_column])
    boundary = pd.Timestamp(test_start)
    if boundary.tzinfo is None:
        raise DataContractError("test_start must be timezone-aware")
    boundary = boundary.tz_convert("UTC")
    train = np.flatnonzero(((issue < boundary) & (label_available <= boundary)).to_numpy())
    test = np.flatnonzero((issue >= boundary).to_numpy())
    if not len(train) or not len(test):
        raise DataContractError("holdout boundary must leave non-empty train and test sets")
    return train, test


def purge_interval_overlap(
    train_indices: np.ndarray,
    frame: pd.DataFrame,
    *,
    validation_start: pd.Timestamp,
    target_start_column: str = "forecast_issued_at",
    target_end_column: str = "target_observed_at",
) -> np.ndarray:
    """Remove training targets whose half-open information interval reaches validation."""
    starts = to_utc(frame[target_start_column])
    ends = to_utc(frame[target_end_column])
    boundary = pd.Timestamp(validation_start)
    if boundary.tzinfo is None:
        raise DataContractError("validation_start must be timezone-aware")
    keep = (starts.iloc[train_indices] < boundary) & (ends.iloc[train_indices] <= boundary)
    return train_indices[keep.to_numpy()]
