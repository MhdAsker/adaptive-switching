"""Timezone and information-availability utilities."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from electricity_moe.data.errors import DataContractError, FutureInformationError


def to_utc(
    values: pd.Series | Iterable[object], *, assume_timezone: str | None = None
) -> pd.Series:
    """Return timezone-aware UTC timestamps, refusing ambiguous naive data by default."""
    series = pd.Series(values, copy=False)
    parsed = pd.to_datetime(series, errors="raise")
    if parsed.dt.tz is None:
        if assume_timezone is None:
            raise DataContractError("naive timestamps require an explicit assume_timezone")
        try:
            parsed = parsed.dt.tz_localize(
                assume_timezone, ambiguous="raise", nonexistent="raise"
            )
        except Exception as exc:
            raise DataContractError(f"cannot localize timestamps safely: {exc}") from exc
    return parsed.dt.tz_convert("UTC")


def add_availability_delay(
    frame: pd.DataFrame,
    *,
    publication_column: str = "published_at",
    delay_minutes: int,
    output_column: str = "available_at",
) -> pd.DataFrame:
    if delay_minutes < 0:
        raise DataContractError("availability delay cannot be negative")
    result = frame.copy()
    published = to_utc(result[publication_column])
    result[output_column] = published + pd.to_timedelta(delay_minutes, unit="m")
    return result


def assert_available(
    frame: pd.DataFrame,
    *,
    issuance_column: str = "forecast_issued_at",
    availability_column: str = "available_at",
) -> None:
    issued = to_utc(frame[issuance_column])
    available = to_utc(frame[availability_column])
    bad = available > issued
    if bad.any():
        examples = frame.loc[bad, [issuance_column, availability_column]].head(3).to_dict("records")
        raise FutureInformationError(
            f"{int(bad.sum())} rows contain future information; examples={examples}"
        )


def target_observed_at(
    delivery_start: pd.Series,
    *,
    window_end_minutes_before_delivery: int = 30,
    publication_delay_minutes: int = 0,
) -> pd.Series:
    """Time at which a completed transaction aggregation is legitimately known."""
    starts = to_utc(delivery_start)
    if window_end_minutes_before_delivery < 0 or publication_delay_minutes < 0:
        raise DataContractError("target timing offsets must be non-negative")
    return starts - pd.to_timedelta(window_end_minutes_before_delivery, unit="m") + pd.to_timedelta(
        publication_delay_minutes, unit="m"
    )


def select_latest_vintage(
    frame: pd.DataFrame,
    issuance_times: pd.DataFrame,
    *,
    valid_time: str = "event_time",
    publication_time: str = "available_at",
    issuance_time: str = "forecast_issued_at",
    by: list[str] | None = None,
) -> pd.DataFrame:
    """Select the latest forecast vintage available at each issuance timestamp."""
    keys = by or []
    left = issuance_times.copy()
    right = frame.copy()
    for data, cols in (
        (left, [valid_time, issuance_time]),
        (right, [valid_time, publication_time]),
    ):
        for col in cols:
            data[col] = to_utc(data[col])
    join_keys = [*keys, valid_time]
    left = left.sort_values([issuance_time, *join_keys])
    right = right.sort_values([publication_time, *join_keys])
    result = pd.merge_asof(
        left,
        right,
        left_on=issuance_time,
        right_on=publication_time,
        by=join_keys,
        direction="backward",
        allow_exact_matches=True,
    )
    matched = result[publication_time].notna()
    if matched.any():
        assert_available(
            result.loc[matched],
            issuance_column=issuance_time,
            availability_column=publication_time,
        )
    return result

