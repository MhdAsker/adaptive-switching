"""Develop and freeze the battery protocol or replay its reserved economic sample."""

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from electricity_moe.config import load_config
from electricity_moe.trading.constraints import Product
from electricity_moe.trading.execution import Quote
from electricity_moe.trading.experiment import Market, TradingConfig, compare_strategies
from electricity_moe.trading.rolling_horizon import grid
from electricity_moe.trading.sensitivity import break_even, scenarios

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def code_version():
    paths = sorted([*ROOT.glob("src/electricity_moe/**/*.py"), Path(__file__).resolve()])
    return hashlib.sha256("".join(digest(p) for p in paths).encode()).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_market(path: Path, mode: str):
    provenance = load_json(path / "manifest.json")
    for field in ("provider", "license_basis", "market_area", "rules_version", "provenance"):
        if not isinstance(provenance.get(field), str) or not provenance[field].strip():
            raise ValueError(f"market manifest requires {field}")
    if provenance["market_area"] != "DE_LU" or provenance.get("data_kind") != "historical":
        raise ValueError("the research CLI requires reviewed historical DE-LU data")

    def frame(name, required=False):
        filename = f"{name}.parquet"
        checksum = provenance["files"].get(filename)
        if checksum is None and not required:
            return None
        location = path / filename
        if not checksum or digest(location) != checksum:
            raise ValueError(f"missing or incorrect digest for {filename}")
        return pd.read_parquet(location)

    def market(prefix=""):
        contracts = frame(prefix + "products", required=not prefix)
        if contracts is None:
            return None
        products = grid([Product.model_validate(row) for row in contracts.to_dict("records")])
        quotes = frame(prefix + "quotes", required=mode == "quotes" and not prefix)
        archive = frame(prefix + "settlement", required=mode == "index_proxy")
        settlement = {}
        if archive is not None:
            if archive["delivery_start"].duplicated().any():
                raise ValueError("duplicate settlement products")
            settlement = archive.set_index("delivery_start")["price_eur_mwh"].to_dict()
            if not set(p.start for p in products) <= set(settlement):
                raise ValueError("settlement does not cover the physical delivery grid")
        if quotes is not None and quotes.empty:
            raise ValueError("quote archive has no observations")
        observed = (
            []
            if quotes is None
            else [Quote.model_validate(row) for row in quotes.to_dict("records")]
        )
        return Market(products, observed, settlement)

    primary = market()
    day_ahead = market("da_") if mode == "index_proxy" else None
    if day_ahead is not None and (
        [p.start for p in day_ahead.products] != [p.start for p in primary.products]
    ):
        raise ValueError("day-ahead and intraday delivery grids differ")
    return primary, day_ahead, frame("references"), provenance


def metadata(market, config):
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    return {
        "market": market,
        "configuration": config.model_dump(),
        "code_sha256": code_version(),
        "git_commit": git.stdout.strip() if git.returncode == 0 else None,
        "packages": {
            x: importlib.metadata.version(x) for x in ("numpy", "pandas", "scipy", "pyarrow")
        },
        "generated_at": datetime.now(UTC).isoformat(),
        "research_seed": 20261225,
    }


def write(destination, tables, receipt):
    if destination.exists():
        raise ValueError("use a new run directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".phase4-") as tmp:
        pending = Path(tmp) / "run"
        pending.mkdir()
        for key, table in tables.items():
            table.to_parquet(pending / f"{key}.parquet", index=False)
        (pending / "run.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        pending.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["develop", "final"])
    parser.add_argument("--phase3", type=Path, required=True, help="Phase 3 development run")
    parser.add_argument("--market", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/battery.yaml"))
    parser.add_argument("--output", type=Path, required=True, help="Phase 4 development run")
    parser.add_argument(
        "--sensitivity", action="store_true", help="Predeclared validation scenarios"
    )
    args = parser.parse_args()
    frozen_path = args.phase3 / "frozen.json"
    phase3 = load_json(frozen_path)
    cutoff = pd.Timestamp(phase3["reserved_test_start"])
    final = args.stage == "final"
    if final:
        if (args.output / "final").exists():
            raise ValueError("the reserved economic interval has already been replayed")
        economics_freeze = load_json(args.output / "run.json")
        if (
            economics_freeze["phase3_freeze_sha256"] != digest(frozen_path)
            or economics_freeze["code_sha256"] != code_version()
        ):
            raise ValueError(
                "Phase 3 specification or Phase 4 code differs from the economic freeze"
            )
        config = TradingConfig.model_validate(economics_freeze["configuration"])
        drift = economics_freeze["drift_stream"]
        phase = args.phase3 / "final"
        phase_result = load_json(phase / "final_run.json")
        if phase_result["freeze_sha256"] != digest(frozen_path):
            raise ValueError("Phase 3 final archive differs from the registered specification")
    else:
        config = load_config(args.config, TradingConfig)
        phase = args.phase3
        scores = pd.read_parquet(phase / "evaluation.parquet")
        eligible = scores.loc[
            scores["slice"].eq("overall") & scores["strategy_id"].isin(["B14", "B15"])
        ]
        ranking = eligible.dropna(subset=["mae"]).sort_values(["mae", "strategy_id"])
        drift = None if ranking.empty else ranking["strategy_id"].iloc[0]
    products, da, references, provenance = load_market(args.market, config.execution.mode)
    first, last = products.products[0].start, products.products[-1].end
    if final:
        if first < cutoff or last > pd.Timestamp(phase3["reserved_test_end"]):
            raise ValueError("market grid lies outside the reserved window")
        for field in ("market_area", "provider", "rules_version"):
            if provenance[field] != economics_freeze["market"][field]:
                raise ValueError(
                    "market source or rule version differs from the development protocol"
                )
    elif last > cutoff or first < pd.Timestamp(phase3["validation_start"]):
        raise ValueError("market grid lies outside development validation")
    forecasts = pd.read_parquet(phase / "forecasts.parquet")
    if references is not None:
        if not set(references["strategy_id"]) <= {"DA_FORECAST", "DA_REFERENCE"}:
            raise ValueError("references may only supply day-ahead forecast/reference curves")
        forecasts = pd.concat([forecasts, references], ignore_index=True)
    start = first - pd.Timedelta(hours=1)
    if da is not None:
        start = min(start, da.products[0].opens)
    scored = pd.read_parquet(phase / "scored.parquet")
    if not final:
        # Select a shared horizon on the static benchmark, independently of adaptive profits.
        candidates = []
        for hours in (1, 3, 6, 12, 24):
            choice = config.model_copy(
                update={"policy": config.policy.model_copy(update={"horizon_hours": hours})}
            )
            static = forecasts.loc[forecasts["strategy_id"].isin(["B04", "DA_REFERENCE"])]
            table = compare_strategies(products, static, choice, start, bound=False)["summary"]
            cell = table.loc[table["strategy"].eq("T04") & table["status"].eq("complete")]
            if not cell.empty:
                candidates.append((float(cell["profit_eur"].iloc[0]), hours, choice))
        if not candidates:
            raise ValueError("no complete static development run to select the economic horizon")
        config = min(candidates, key=lambda x: (-x[0], x[1]))[2]
    result = compare_strategies(
        products, forecasts, config, start, drift=drift, day_ahead=da, scored=scored
    )
    receipt = {
        **metadata(provenance, config),
        "stage": args.stage,
        "drift_stream": drift,
        "phase3_freeze_sha256": digest(frozen_path),
        "forecast_sha256": digest(phase / "forecasts.parquet"),
        "delivery_start": first.isoformat(),
        "delivery_end": last.isoformat(),
    }
    if not final:
        result["policy_validation"] = pd.DataFrame(
            [(p, h) for p, h, _ in candidates], columns=["profit_eur", "horizon_hours"]
        )
    if args.sensitivity and not final:
        runs = []
        for factor, value, scenario in scenarios(config):
            table = compare_strategies(
                products, forecasts, scenario, start, drift=drift, day_ahead=da, bound=False
            )["summary"]
            runs.append(table.assign(factor=factor, value=value))
        result["sensitivity"] = pd.concat(runs, ignore_index=True)
        result["break_even"] = break_even(result["sensitivity"])
    write(args.output / "final" if final else args.output, result, receipt)


if __name__ == "__main__":
    main()
