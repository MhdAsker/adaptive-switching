"""Typed metadata and tabular data contracts."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DataKind(StrEnum):
    OBSERVATION = "observation"
    FORECAST = "forecast"
    TRANSACTION = "transaction"
    INDEX = "index"
    SYNTHETIC_TEST = "synthetic_test"


class ColumnRule(BaseModel):
    name: str
    dtype: str | None = None
    nullable: bool = True
    unit: str | None = None


class FrameContract(BaseModel):
    name: str
    columns: list[ColumnRule]
    unique_by: list[str] = Field(default_factory=list)
    utc_columns: list[str] = Field(default_factory=list)


class ProvenanceRecord(BaseModel):
    """Sidecar metadata written for each immutable raw payload."""

    model_config = ConfigDict(extra="forbid")

    source_name: str
    source_url: str | None = None
    retrieved_at: datetime
    content_sha256: str
    local_path: Path
    data_kind: DataKind
    license: str | None = None
    query: dict[str, Any] = Field(default_factory=dict)
    publication_delay_minutes: int = Field(default=0, ge=0)
    is_synthetic: bool = False

    @field_validator("retrieved_at")
    @classmethod
    def require_aware_datetime(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("retrieved_at must be timezone-aware")
        return value

    @field_validator("is_synthetic")
    @classmethod
    def synthetic_kind_must_match(cls, value: bool, info: Any) -> bool:
        kind = info.data.get("data_kind")
        if value and kind != DataKind.SYNTHETIC_TEST:
            raise ValueError("synthetic payloads must use data_kind=synthetic_test")
        return value


CORE_TIME_COLUMNS = (
    "event_time",
    "published_at",
    "available_at",
    "forecast_issued_at",
    "delivery_start",
    "delivery_end",
    "target_observed_at",
)

