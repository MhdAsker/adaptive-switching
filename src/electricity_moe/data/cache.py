"""Content-addressed, non-destructive raw-data cache."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from electricity_moe.data.contracts import DataKind, ProvenanceRecord


class ImmutableRawCache:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def store(
        self,
        payload: bytes,
        *,
        source_name: str,
        extension: str,
        source_url: str | None = None,
        data_kind: DataKind = DataKind.OBSERVATION,
        license_name: str | None = None,
        query: dict[str, Any] | None = None,
        is_synthetic: bool = False,
    ) -> ProvenanceRecord:
        digest = hashlib.sha256(payload).hexdigest()
        source_dir = self.root / source_name
        source_dir.mkdir(parents=True, exist_ok=True)
        data_path = source_dir / f"{digest}.{extension.lstrip('.')}"
        if not data_path.exists():
            data_path.write_bytes(payload)
        record = ProvenanceRecord(
            source_name=source_name,
            source_url=source_url,
            retrieved_at=datetime.now(UTC),
            content_sha256=digest,
            local_path=data_path,
            data_kind=data_kind,
            license=license_name,
            query=query or {},
            is_synthetic=is_synthetic,
        )
        metadata_path = data_path.with_suffix(data_path.suffix + ".metadata.json")
        if not metadata_path.exists():
            metadata_path.write_text(
                json.dumps(record.model_dump(mode="json"), indent=2, sort_keys=True),
                encoding="utf-8",
            )
        return record

