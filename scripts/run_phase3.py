"""Develop and freeze Phase 3, or evaluate its reserved chronological period."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from electricity_moe.backtesting.model_schedule import scheduled_predictions
from electricity_moe.backtesting.phase2 import DatasetManifest
from electricity_moe.backtesting.phase3_experiment import (
    ExperimentConfig,
    ablation_results,
    evaluate_replay,
    select_validation_settings,
)
from electricity_moe.backtesting.walk_forward import _boundary, policies, walk_forward
from electricity_moe.config import load_config
from electricity_moe.data.errors import DataContractError
from electricity_moe.features.expert_inputs import ISSUE
from electricity_moe.online.state import OnlineConfig
from electricity_moe.visualization.adaptive import save_figures

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def code_version() -> str:
    paths = sorted([*ROOT.glob("src/electricity_moe/**/*.py"), Path(__file__).resolve()])
    payload = "\n".join(f"{p.relative_to(ROOT).as_posix()} {digest(p)}" for p in paths)
    return hashlib.sha256(payload.encode()).hexdigest()


def phase2(path: Path):
    files = ("run.json", "validation_predictions.parquet", "validation_outcomes.parquet")
    manifest = json.loads((path / files[0]).read_text(encoding="utf-8"))
    DatasetManifest.model_validate(manifest["dataset"])
    hashes = {name: digest(path / name) for name in files}
    issued = pd.read_parquet(path / files[1])
    if not issued["data_version"].eq(manifest["dataset"]["sha256"]).all():
        raise DataContractError("Phase 2 rows do not match the dataset manifest")
    if not issued.empty and (issued[ISSUE] >= _boundary(manifest["reserved_test_start"])).any():
        raise DataContractError("Phase 2 export crosses its reserved test boundary")
    cutoffs = {fold["fold"]: _boundary(fold["train_end"]) for fold in manifest["folds"]}
    cutoff = issued["fold"].map(cutoffs)
    if cutoff.isna().any() or (cutoff > issued[ISSUE]).any():
        raise DataContractError("Phase 2 issuance does not match an eligible model fit cutoff")
    if "model_fitted_at" in issued and not issued["model_fitted_at"].eq(cutoff).all():
        raise DataContractError("Phase 2 model fit timestamps conflict with its fold manifest")
    issued["model_fitted_at"] = cutoff
    return manifest, hashes, issued, pd.read_parquet(path / files[2])


def write_run(destination: Path, tables: dict, metadata: dict, meta_name: str) -> None:
    if destination.exists():
        raise DataContractError(f"experiment directory already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".phase3-") as directory:
        staging = Path(directory) / "run"
        staging.mkdir()
        for name, table in tables.items():
            saved = table.copy()
            if name in {"decisions", "outcomes"}:
                # Encode nested audit fields for interoperable Parquet readers.
                for column in saved.select_dtypes(include="object"):
                    if saved[column].map(lambda v: isinstance(v, (list, dict))).any():
                        saved[column] = saved[column].map(lambda v: json.dumps(v, allow_nan=False))
            saved.to_parquet(staging / f"{name}.parquet", index=False)
        (staging / meta_name).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        save_figures(tables, staging / "figures")
        staging.rename(destination)


def develop(args) -> None:
    manifest, hashes, issued, outcomes = phase2(args.phase2)
    boundary = _boundary(manifest["reserved_test_start"])
    start = _boundary(args.validation_start)
    test_end = _boundary(args.test_end)
    if not start < boundary < test_end:
        raise DataContractError("validation start, reserved start, and test end must be ordered")
    if args.retrain_days is not None and args.retrain_days < 1:
        raise DataContractError("retraining spacing must be positive")
    if args.rolling_days is not None and args.rolling_days < 1:
        raise DataContractError("rolling training duration must be positive")
    cfg = load_config(args.config, ExperimentConfig)
    (chosen, kind), selected, scores = select_validation_settings(
        issued, outcomes, start, boundary, cfg
    )
    declared = {**policies(cfg.online), "selected": (chosen, kind)}
    tables = walk_forward(
        issued, outcomes, start=start, end=boundary, config=cfg.online, selected_policies=declared
    )
    tables.update(evaluate_replay(tables, cfg))
    variant_path = args.phase2 / "validation_prediction_variants.parquet"
    variants = pd.read_parquet(variant_path) if variant_path.is_file() else None
    tables["ablations"] = ablation_results(issued, outcomes, start, boundary, cfg.online, variants)
    tables["sensitivity"] = scores
    # Estimate the final static comparator once on all matured development predictions.
    from electricity_moe.backtesting.walk_forward import _events, _inputs, _static

    x, y = _inputs(issued, outcomes, boundary)
    cached, feedback = _events(x, y)
    best, weights = _static((cached[key], item) for key, item in feedback.items())
    if best is None:
        raise DataContractError("no complete eligible development forecasts for static comparators")
    metadata = {
        "version": 1,
        "code_sha256": code_version(),
        "phase2_files": hashes,
        "variant_sha256": digest(variant_path) if variants is not None else None,
        "reserved_test_start": boundary.isoformat(),
        "reserved_test_end": test_end.isoformat(),
        "validation_start": start.isoformat(),
        "config": cfg.model_dump(),
        "selected_validation_candidate": selected,
        "selected_config": chosen.model_dump(),
        "selected_kind": kind,
        "static_best": best,
        "static_weights": weights.tolist(),
        "retrain_days": args.retrain_days,
        "rolling_days": args.rolling_days,
    }
    write_run(args.output, tables, metadata, "frozen.json")


def evaluate_final(args) -> None:
    destination = args.development / "final"
    if destination.exists():
        raise DataContractError("the reserved period already has a final evaluation")
    freeze_path = args.development / "frozen.json"
    frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
    if frozen["version"] != 1 or code_version() != frozen["code_sha256"]:
        raise DataContractError("code differs from frozen development specification")
    prior_run, hashes, prior_issuance, prior_outcomes = phase2(args.phase2)
    if hashes != frozen["phase2_files"]:
        raise DataContractError("Phase 2 development artifacts differ from freeze")
    manifest = DatasetManifest.model_validate_json(args.manifest.read_text(encoding="utf-8"))
    if (
        digest(args.snapshots) != manifest.sha256
        or manifest.target != prior_run["dataset"]["target"]
        or manifest.methodology_version != prior_run["dataset"]["methodology_version"]
    ):
        raise DataContractError("holdout snapshot provenance does not match the frozen target")
    start, end = _boundary(frozen["reserved_test_start"]), _boundary(frozen["reserved_test_end"])
    if end <= start:
        raise DataContractError("final end must be after the reserved test start")
    snapshots = pd.read_parquet(args.snapshots)
    kind = "index" if manifest.target == "epex_id1_15m" else "transaction"
    if not snapshots["data_kind"].eq(kind).all():
        raise DataContractError("final data must consist of verified continuous intraday snapshots")
    cutoffs = (
        [start]
        if frozen["retrain_days"] is None
        else list(
            pd.date_range(
                start, end, freq=pd.Timedelta(days=frozen["retrain_days"]), inclusive="left"
            )
        )
    )
    issued, outcomes = scheduled_predictions(
        snapshots,
        prior_run,
        cutoffs=cutoffs,
        end=end,
        recipe_cutoff=start,
        data_version=manifest.sha256,
        rolling_days=frozen["rolling_days"],
    )
    cfg = ExperimentConfig.model_validate(frozen["config"])
    declared = {
        **policies(cfg.online),
        "selected": (
            OnlineConfig.model_validate(frozen["selected_config"]),
            frozen["selected_kind"],
        ),
    }
    run = walk_forward(
        pd.concat([prior_issuance, issued], ignore_index=True),
        pd.concat([prior_outcomes, outcomes], ignore_index=True),
        start=start,
        end=end,
        config=cfg.online,
        selected_policies=declared,
        frozen_static=(frozen["static_best"], np.asarray(frozen["static_weights"])),
    )
    run.update(evaluate_replay(run, cfg))
    metadata = {
        "freeze_sha256": digest(freeze_path),
        "holdout": manifest.model_dump(),
        "end": end.isoformat(),
        "fit_cutoffs": [x.isoformat() for x in cutoffs],
    }
    write_run(destination, run, metadata, "final_run.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    dev = sub.add_parser("develop")
    dev.add_argument("--phase2", required=True, type=Path)
    dev.add_argument("--validation-start", required=True)
    dev.add_argument("--test-end", required=True)
    dev.add_argument("--output", required=True, type=Path)
    dev.add_argument("--config", type=Path, default=Path("configs/phase3.yaml"))
    dev.add_argument("--retrain-days", type=int)
    dev.add_argument("--rolling-days", type=int)
    final = sub.add_parser("final")
    final.add_argument("--development", required=True, type=Path)
    final.add_argument("--phase2", required=True, type=Path)
    final.add_argument("--snapshots", required=True, type=Path)
    final.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    (develop if args.action == "develop" else evaluate_final)(args)


if __name__ == "__main__":
    main()
