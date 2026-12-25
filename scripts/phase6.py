"""Acquire and test the public alternative ID-AEP research target."""

import argparse
from datetime import date
from pathlib import Path

from electricity_moe.backtesting.idaep import experiment, refresh_diagnostics
from electricity_moe.data.entsoe import download
from electricity_moe.data.idaep_snapshots import prepare
from electricity_moe.data.phase6_sources import download_idaep, download_weather


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest="action", required=True)
    acquire = action.add_parser("acquire")
    acquire.add_argument("source", choices=("idaep", "auction", "weather"))
    acquire.add_argument("start")
    acquire.add_argument("end")
    acquire.add_argument("--raw", type=Path, default=Path("data/raw/phase6"))
    build = action.add_parser("prepare")
    build.add_argument("output", type=Path)
    build.add_argument("--raw", type=Path, default=Path("data/raw/phase6"))
    build.add_argument("--no-weather", action="store_true")
    fit = action.add_parser("run")
    fit.add_argument("dataset", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("--mode", choices=("weather", "market"), default="weather")
    fit.add_argument("--config", type=Path, default=Path("configs/intraday_idaep.yaml"))
    report = action.add_parser("diagnostics")
    report.add_argument("output", type=Path)
    report.add_argument("--dataset", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        result = prepare(args.raw, args.output, include_weather=not args.no_weather)
        print(f"Prepared {result['rows']:,} products and {result['weather_run_count']} IFS runs")
    elif args.action == "run":
        experiment(args.dataset, args.output, args.config, args.mode)
    elif args.action == "diagnostics":
        refresh_diagnostics(args.output, args.dataset)
    elif args.source == "auction":
        receipts = download(
            "day_ahead_price", args.start, args.end, args.raw / "entsoe", frequency="QS"
        )
        print(f"Archived {len(receipts)} ENTSO-E auction XML responses")
    else:
        first, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
        missing = []
        receipts = (
            download_idaep(args.raw / "idaep", first, end)
            if args.source == "idaep"
            else download_weather(args.raw / "weather", first, end, missing=missing)
        )
        count = sum(1 for _ in receipts)
        print(
            f"Archived {count} {args.source} responses. Missing archive runs: {', '.join(missing)}"
        )


if __name__ == "__main__":
    main()
