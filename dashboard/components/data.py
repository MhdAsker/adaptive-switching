"""Read only existing research artifacts and their provenance."""

import json
from pathlib import Path

import pandas as pd


def receipt(root: Path) -> dict:
    for name in ("run.json", "final_run.json", "frozen.json"):
        path = root / name
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return {}


def artifact(root: Path, name: str) -> pd.DataFrame:
    if name not in {
        "forecasts",
        "decisions",
        "scored",
        "evaluation",
        "statistical_tests",
        "ablations",
        "sensitivity",
        "shap_summary",
        "summary",
        "dispatch",
        "daily",
        "monthly",
        "orders",
        "outstanding",
        "fills",
        "commitments",
        "economic_tests",
        "regime_economics",
        "break_even",
        "coverage",
        "accuracy_economics",
        "market_overview",
    }:
        raise ValueError("unrecognized dashboard table")
    path = root / f"{name}.parquet"
    return pd.read_parquet(path) if path.is_file() else pd.DataFrame()


def evidence(manifest: dict) -> str:
    if manifest.get("data_kind") == "synthetic_test":
        return "Illustrative software demonstration"
    if manifest.get("market", {}).get("data_kind") == "historical":
        mode = manifest.get("configuration", {}).get("execution", {}).get("mode")
        return (
            "Historical index-based economic proxy"
            if mode == "index_proxy"
            else "Simulated executions on historical quotes"
        )
    if any(field in manifest for field in ("dataset", "holdout", "selected_config")):
        return "Historical forecasting evaluation"
    return "Awaiting audited research artifacts"
