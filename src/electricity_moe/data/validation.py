"""DataFrame validation without hidden coercion."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from electricity_moe.data.contracts import FrameContract
from electricity_moe.data.errors import DataContractError
from electricity_moe.data.time import to_utc


@dataclass(frozen=True)
class QualityReport:
    rows: int
    duplicate_rows: int
    missing_by_column: dict[str, int]


def validate_frame(frame: pd.DataFrame, contract: FrameContract) -> QualityReport:
    required = {rule.name for rule in contract.columns}
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise DataContractError(f"{contract.name}: missing columns {sorted(missing_columns)}")

    for rule in contract.columns:
        if not rule.nullable and frame[rule.name].isna().any():
            raise DataContractError(f"{contract.name}: nulls prohibited in {rule.name}")
        if rule.dtype and str(frame[rule.name].dtype) != rule.dtype:
            raise DataContractError(
                f"{contract.name}: {rule.name} has {frame[rule.name].dtype}, expected {rule.dtype}"
            )

    for column in contract.utc_columns:
        normalized = to_utc(frame[column])
        if str(normalized.dtype) != "datetime64[ns, UTC]":
            raise DataContractError(f"{contract.name}: {column} is not UTC")

    duplicate_count = 0
    if contract.unique_by:
        duplicates = frame.duplicated(contract.unique_by, keep=False)
        duplicate_count = int(duplicates.sum())
        if duplicate_count:
            raise DataContractError(
                f"{contract.name}: {duplicate_count} duplicate rows by {contract.unique_by}"
            )

    return QualityReport(
        rows=len(frame),
        duplicate_rows=duplicate_count,
        missing_by_column={name: int(frame[name].isna().sum()) for name in sorted(required)},
    )


def drop_exact_duplicates(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    duplicates = frame.duplicated(keep="first")
    return frame.loc[~duplicates].copy(), int(duplicates.sum())

