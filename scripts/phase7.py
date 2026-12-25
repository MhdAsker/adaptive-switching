"""Reproduce the Phase 7 exploratory ID-AEP study from local archives."""

import argparse
import shutil
import subprocess
from datetime import date
from pathlib import Path

from electricity_moe.backtesting.phase7 import _digest, _write, run
from electricity_moe.config import load_yaml
from electricity_moe.data.phase6_sources import download_weather


def archive(reference, phase6, snapshots, commit):
    reference.mkdir(parents=True, exist_ok=False)
    for source in (phase6 / "final", phase6 / "market-only", snapshots):
        shutil.copytree(source, reference / source.name)
    subprocess.run(
        ["git", "archive", "--format=zip", "-o", str(reference / f"source-{commit}.zip"), commit],
        check=True,
    )
    hashes = {
        p.relative_to(reference).as_posix(): _digest(p)
        for p in sorted(reference.rglob("*"))
        if p.is_file()
    }
    _write(reference / "reference.json", {"commit": commit, "files": hashes})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("archive", "weather", "fit", "report"))
    parser.add_argument("--reference", type=Path, default=Path("artifacts/phase7/reference_phase6"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase7/study"))
    parser.add_argument("--weather", type=Path, default=Path("data/raw/phase7_weather"))
    parser.add_argument("--config", type=Path, default=Path("configs/phase7.yaml"))
    parser.add_argument("--public", type=Path, default=Path("reports/phase7"))
    parser.add_argument("--phase6", type=Path, default=Path("artifacts/phase6/idaep"))
    parser.add_argument("--snapshots", type=Path, default=Path("data/processed/phase6-idaep"))
    args = parser.parse_args()
    if args.action == "archive":
        archive(
            args.reference, args.phase6, args.snapshots, load_yaml(args.config)["reference_commit"]
        )
    elif args.action == "weather":
        base = Path("data/raw/phase6/weather")
        if not args.weather.exists() and base.is_dir():
            shutil.copytree(base, args.weather)
        missing = []
        seen = sum(
            1
            for _ in download_weather(
                args.weather,
                date(2024, 4, 4),
                date(2026, 12, 24),
                workers=6,
                missing=missing,
                step_days=1,
            )
        )
        print(f"Available daily IFS runs: {seen}. Missing archive dates: {len(missing)}.")
    elif args.action == "fit":
        run(args.reference, args.output, args.weather, args.config)
    else:
        from electricity_moe.backtesting.phase7_report import report

        report(args.reference, args.output, args.public)


if __name__ == "__main__":
    main()
