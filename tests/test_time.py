from __future__ import annotations

import pandas as pd
import pytest

from electricity_moe.data.errors import DataContractError, FutureInformationError
from electricity_moe.data.time import (
    add_availability_delay,
    assert_available,
    select_latest_vintage,
    target_observed_at,
    to_utc,
)


def test_naive_timestamp_requires_assumption() -> None:
    with pytest.raises(DataContractError, match="assume_timezone"):
        to_utc(pd.Series(["2025-01-01 12:00"]))


@pytest.mark.parametrize("value", ["2025-03-30 02:15", "2025-10-26 02:15"])
def test_berlin_dst_nonexistent_or_ambiguous_is_rejected(value: str) -> None:
    with pytest.raises(DataContractError, match="localize"):
        to_utc(pd.Series([value]), assume_timezone="Europe/Berlin")


def test_dst_days_have_92_and_100_quarters() -> None:
    spring_start = pd.Timestamp("2025-03-30", tz="Europe/Berlin").tz_convert("UTC")
    spring_end = pd.Timestamp("2025-03-31", tz="Europe/Berlin").tz_convert("UTC")
    autumn_start = pd.Timestamp("2025-10-26", tz="Europe/Berlin").tz_convert("UTC")
    autumn_end = pd.Timestamp("2025-10-27", tz="Europe/Berlin").tz_convert("UTC")
    assert int((spring_end - spring_start) / pd.Timedelta(minutes=15)) == 92
    assert int((autumn_end - autumn_start) / pd.Timedelta(minutes=15)) == 100


def test_future_information_is_rejected() -> None:
    frame = pd.DataFrame(
        {
            "forecast_issued_at": pd.to_datetime(["2025-01-01T10:00Z"]),
            "available_at": pd.to_datetime(["2025-01-01T10:01Z"]),
        }
    )
    with pytest.raises(FutureInformationError):
        assert_available(frame)


def test_target_observation_delay() -> None:
    delivery = pd.Series(pd.to_datetime(["2025-01-01T12:00Z"]))
    observed = target_observed_at(
        delivery, window_end_minutes_before_delivery=30, publication_delay_minutes=2
    )
    assert observed.iloc[0] == pd.Timestamp("2025-01-01T11:32Z")


def test_configured_availability_delay() -> None:
    frame = pd.DataFrame({"published_at": pd.to_datetime(["2025-01-01T10:00Z"])})
    result = add_availability_delay(frame, delay_minutes=7)
    assert result.loc[0, "available_at"] == pd.Timestamp("2025-01-01T10:07Z")


def test_latest_available_forecast_vintage() -> None:
    vintages = pd.DataFrame(
        {
            "event_time": pd.to_datetime(["2025-01-02T12:00Z"] * 3),
            "available_at": pd.to_datetime(
                ["2025-01-01T08:00Z", "2025-01-01T10:00Z", "2025-01-01T12:00Z"]
            ),
            "forecast_mw": [100.0, 110.0, 999.0],
        }
    )
    issues = pd.DataFrame(
        {
            "event_time": pd.to_datetime(["2025-01-02T12:00Z"]),
            "forecast_issued_at": pd.to_datetime(["2025-01-01T10:30Z"]),
        }
    )
    result = select_latest_vintage(vintages, issues)
    assert result.loc[0, "forecast_mw"] == 110.0

