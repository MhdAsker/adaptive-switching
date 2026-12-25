"""Persist deterministic demo tables under the ignored artifact directory."""

import ast
import hashlib
import json
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from threading import RLock

from electricity_moe.terminal import demo
from electricity_moe.terminal.replay import json_value, parquet_folder
from electricity_moe.trading import rolling_horizon

CACHE_VERSION = hashlib.sha256(
    "".join(
        ast.dump(ast.parse(Path(module.__file__).read_text(encoding="utf-8")))
        for module in (demo, rolling_horizon)
    ).encode()
).hexdigest()[:12]
CACHE_ROOT = Path(os.getenv("MOE_TERMINAL_CACHE", "artifacts/terminal-demo")) / CACHE_VERSION
_BUILD_LOCK = RLock()


def demo_bundle(battery):
    with _BUILD_LOCK:
        return _cached_bundle(battery)


@lru_cache(maxsize=3)
def _cached_bundle(battery):
    destination = CACHE_ROOT / battery
    metadata = destination / "demo.json"
    if metadata.is_file():
        spec = json.loads(metadata.read_text(encoding="utf-8"))
        groups = [
            parquet_folder(destination / label, spec[label])
            for label in ("forecast", "trading", "research")
        ]
        return (*groups, spec["config"])
    forecast, report, _, _ = demo.demo_forecasts()
    trading, config = demo.demo_trading(battery)
    forecast = {
        k: v for k, v in forecast.items() if k in {"forecasts", "decisions", "outcomes", "inputs"}
    }
    research = {
        **{k: v for k, v in report.items() if k != "scored"},
        **{
            k: trading[k]
            for k in ("summary", "economic_tests", "regime_economics", "coverage")
            if k in trading
        },
    }
    spec = {"data_kind": "synthetic_demonstration", "config": config.model_dump()}
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE_ROOT, prefix="building-") as work:
        staged = Path(work) / "bundle"
        staged.mkdir()
        for label, tables in (("forecast", forecast), ("trading", trading), ("research", research)):
            path = staged / label
            path.mkdir()
            spec[label] = list(tables)
            for name, table in tables.items():
                saved = table.copy()
                for column in saved.select_dtypes(include="object"):
                    if saved[column].map(lambda v: isinstance(v, (list, dict, tuple))).any():
                        saved[column] = saved[column].map(lambda v: json.dumps(json_value(v)))
                saved.to_parquet(path / f"{name}.parquet", index=False)
        (staged / "demo.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
        try:
            staged.rename(destination)
        except OSError:
            if not metadata.is_file():
                raise
    return forecast, trading, research, spec["config"]


if __name__ == "__main__":
    for preset in ("2h", "1h", "4h"):
        demo_bundle(preset)
        print(f"Prepared illustrative {preset} replay", flush=True)
