"""Run the Phase 2 validation experiment from an audited development dataset."""

from __future__ import annotations

import argparse
import hashlib
import logging
import tempfile
from pathlib import Path

import pandas as pd

from electricity_moe.backtesting.phase2 import DatasetManifest, Phase2Config, run_validation
from electricity_moe.config import load_config
from electricity_moe.logging import configure_logging
from electricity_moe.visualization.phase2 import save_figures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Audited development-only Parquet snapshots")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--test-start", required=True, help="Aware timestamp of reserved test start"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/phase2.yaml"))
    args = parser.parse_args()
    configure_logging()
    boundary = pd.Timestamp(args.test_start)
    if boundary.tzinfo is None:
        parser.error("--test-start must include an explicit timezone")
    manifest = DatasetManifest.model_validate_json(args.manifest.read_text(encoding="utf-8"))
    with args.input.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if manifest.sha256 != digest:
        parser.error("Parquet SHA-256 differs from the audited manifest")
    if args.output.exists():
        parser.error("use a new run directory")
    config = load_config(args.config, Phase2Config)
    frame = pd.read_parquet(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".phase2-") as directory:
        staging = Path(directory) / "run"
        staging.mkdir()
        tables = run_validation(
            frame, config, boundary, data_version=digest, manifest=manifest, output=staging
        )
        save_figures(tables, staging / "figures")
        staging.rename(args.output)
    logging.info(
        "Wrote %d validation forecasts to %s", len(tables["validation_predictions"]), args.output
    )


if __name__ == "__main__":
    main()
