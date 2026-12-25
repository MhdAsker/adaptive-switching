"""Read only outcome rows released by the replay clock."""

from pathlib import Path

import pandas as pd

from electricity_moe.data.errors import DataContractError


def read_released_outcomes(
    path: Path,
    as_of: pd.Timestamp,
    *,
    after: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Return labels with after < target_observed_at <= as_of, ordered by release."""
    end = pd.Timestamp(as_of)
    if pd.isna(end) or end.tzinfo is None:
        raise DataContractError("feedback cutoff must be an aware timestamp")
    filters = [("target_observed_at", "<=", end.tz_convert("UTC"))]
    if after is not None:
        start = pd.Timestamp(after)
        if pd.isna(start) or start.tzinfo is None or start > end:
            raise DataContractError("feedback lower bound must be aware and at or before cutoff")
        filters.append(("target_observed_at", ">", start.tz_convert("UTC")))
    outcomes = pd.read_parquet(
        path,
        columns=["forecast_id", "target_observed_at", "actual_price"],
        filters=filters,
    )
    return outcomes.dropna(subset=["actual_price"]).sort_values(
        ["target_observed_at", "forecast_id"], ignore_index=True
    )
