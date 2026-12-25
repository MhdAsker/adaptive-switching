"""Availability-aware joins."""

from __future__ import annotations

import pandas as pd

from electricity_moe.data.errors import DataContractError
from electricity_moe.data.time import assert_available, to_utc


def availability_asof_join(
    issuance: pd.DataFrame,
    observations: pd.DataFrame,
    *,
    issuance_column: str = "forecast_issued_at",
    availability_column: str = "available_at",
    by: list[str] | None = None,
    suffix: str = "_source",
) -> pd.DataFrame:
    """Backward join using when a value became available, never its event timestamp."""
    left = issuance.copy()
    right = observations.copy()
    left[issuance_column] = to_utc(left[issuance_column])
    right[availability_column] = to_utc(right[availability_column])
    keys = by or []
    if set(keys) - set(left.columns) or set(keys) - set(right.columns):
        raise DataContractError("all `by` keys must exist on both frames")
    left = left.sort_values([issuance_column, *keys])
    right = right.sort_values([availability_column, *keys])
    result = pd.merge_asof(
        left,
        right,
        left_on=issuance_column,
        right_on=availability_column,
        by=keys or None,
        direction="backward",
        allow_exact_matches=True,
        suffixes=("", suffix),
    )
    matched = result[availability_column].notna()
    if matched.any():
        assert_available(result.loc[matched])
    return result

