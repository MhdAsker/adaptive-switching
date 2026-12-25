"""Composable ingestion sources with retries and explicit licensing boundaries."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from electricity_moe.data.cache import ImmutableRawCache
from electricity_moe.data.contracts import DataKind, ProvenanceRecord
from electricity_moe.data.errors import DataContractError, LicensedDataRequiredError


class DataSource(ABC):
    @abstractmethod
    def fetch(self) -> tuple[pd.DataFrame, ProvenanceRecord | None]:
        """Return data and its provenance record."""


class LocalTabularSource(DataSource):
    def __init__(
        self,
        path: Path,
        *,
        required_columns: tuple[str, ...] = (),
        data_kind: DataKind = DataKind.OBSERVATION,
    ) -> None:
        self.path = path
        self.required_columns = required_columns
        self.data_kind = data_kind

    def fetch(self) -> tuple[pd.DataFrame, ProvenanceRecord | None]:
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        suffix = self.path.suffix.lower()
        if suffix == ".csv":
            frame = pd.read_csv(self.path)
        elif suffix in {".parquet", ".pq"}:
            frame = pd.read_parquet(self.path)
        else:
            raise DataContractError(f"unsupported tabular format: {suffix}")
        missing = set(self.required_columns) - set(frame.columns)
        if missing:
            raise DataContractError(f"missing source columns: {sorted(missing)}")
        return frame, None


class LicensedMarketDataSource(LocalTabularSource):
    REQUIRED = ("delivery_start", "execution_time", "price_eur_mwh", "volume_mwh")

    def __init__(self, path: Path | None) -> None:
        if path is None:
            raise LicensedDataRequiredError(
                "continuous-intraday transactions are required; configure a licensed EPEX file"
            )
        super().__init__(path, required_columns=self.REQUIRED, data_kind=DataKind.TRANSACTION)


class HttpFileSource(DataSource):
    def __init__(
        self,
        url: str,
        *,
        cache: ImmutableRawCache,
        source_name: str,
        extension: str,
        params: dict[str, Any] | None = None,
        timeout_seconds: float = 30.0,
        max_attempts: int = 3,
    ) -> None:
        self.url = url
        self.cache = cache
        self.source_name = source_name
        self.extension = extension
        self.params = params or {}
        self.timeout_seconds = timeout_seconds
        self.max_attempts = max_attempts

    def fetch(self) -> tuple[pd.DataFrame, ProvenanceRecord | None]:
        error: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    response = client.get(self.url, params=self.params)
                    response.raise_for_status()
                record = self.cache.store(
                    response.content,
                    source_name=self.source_name,
                    extension=self.extension,
                    source_url=str(response.url),
                    query=self.params,
                )
                frame = (
                    pd.read_csv(record.local_path)
                    if self.extension.lower() == "csv"
                    else pd.read_parquet(record.local_path)
                )
                return frame, record
            except (httpx.HTTPError, OSError, ValueError) as exc:
                error = exc
                if attempt == self.max_attempts:
                    break
        raise DataContractError(f"download failed after {self.max_attempts} attempts: {error}")

