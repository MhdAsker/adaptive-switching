from __future__ import annotations

from datetime import timedelta

import pandas as pd
import pytest

from electricity_moe.backtesting.splits import (
    PurgedWalkForwardSplit,
    final_holdout_split,
    purge_interval_overlap,
)
from electricity_moe.data.errors import DataContractError


def _frame() -> pd.DataFrame:
    issue = pd.date_range("2025-01-01", periods=30, freq="1D", tz="UTC")
    return pd.DataFrame(
        {"forecast_issued_at": issue, "target_observed_at": issue + pd.Timedelta(hours=1)}
    )


def test_walk_forward_is_chronological_and_purged() -> None:
    frame = _frame()
    splitter = PurgedWalkForwardSplit(
        initial_train=timedelta(days=10),
        validation=timedelta(days=5),
        step=timedelta(days=5),
        purge=timedelta(days=1),
    )
    folds = list(splitter.split(frame))
    assert folds
    for fold in folds:
        assert frame.loc[fold.train, "forecast_issued_at"].max() < fold.validation_start
        assert frame.loc[fold.train, "target_observed_at"].max() <= fold.train_end
        assert set(fold.train).isdisjoint(fold.validation)


def test_unobservable_training_label_is_excluded() -> None:
    frame = _frame()
    frame.loc[5, "target_observed_at"] = pd.Timestamp("2025-02-20", tz="UTC")
    splitter = PurgedWalkForwardSplit(
        initial_train=timedelta(days=10), validation=timedelta(days=5), step=timedelta(days=5)
    )
    first = next(splitter.split(frame))
    assert 5 not in first.train


def test_unsorted_input_rejected() -> None:
    splitter = PurgedWalkForwardSplit(
        initial_train=timedelta(days=10), validation=timedelta(days=5), step=timedelta(days=5)
    )
    with pytest.raises(DataContractError, match="sorted"):
        list(splitter.split(_frame().sample(frac=1, random_state=1)))


def test_final_holdout_requires_observable_train_labels() -> None:
    frame = _frame()
    boundary = pd.Timestamp("2025-01-20", tz="UTC")
    train, test = final_holdout_split(frame, test_start=boundary)
    assert frame.loc[train, "target_observed_at"].max() <= boundary
    assert frame.loc[test, "forecast_issued_at"].min() >= boundary


def test_overlapping_target_window_is_purged() -> None:
    frame = pd.DataFrame(
        {
            "forecast_issued_at": pd.to_datetime(
                ["2025-01-01T09:00Z", "2025-01-01T09:50Z"]
            ),
            "target_observed_at": pd.to_datetime(
                ["2025-01-01T09:30Z", "2025-01-01T10:20Z"]
            ),
        }
    )
    kept = purge_interval_overlap(
        pd.Index([0, 1]).to_numpy(),
        frame,
        validation_start=pd.Timestamp("2025-01-01T10:00Z"),
    )
    assert kept.tolist() == [0]

