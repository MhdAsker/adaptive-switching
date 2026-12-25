"""Serve only registered aggregate reports and local, timestamped research views."""

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from electricity_moe.models.sample_weighting import EXPERT_NAMES
from electricity_moe.terminal.replay import json_value, records

ROOT = Path(__file__).resolve().parents[3]
PUBLIC = ROOT / "reports" / "phase7"
LOCAL = ROOT / "artifacts" / "phase7" / "study"
TABLES = {
    "leaderboard",
    "matched_dayahead",
    "before_after",
    "monthly",
    "rolling",
    "monthly_distributions",
    "annual_distributions",
    "condition_errors",
    "feature_shift",
    "calibration",
    "residuals",
    "expert_correlations",
    "regime_performance",
    "weather_freshness",
    "computation",
    "shap",
    "shap_groups",
    "validation",
    "specialization",
    "bias_methods",
    "shrinkage",
}
router = APIRouter(prefix="/api/lab")


@lru_cache(maxsize=3)
def _read_local(name):
    p = LOCAL / f"{name}.parquet"
    if not p.is_file():
        raise HTTPException(404, "Local Phase 7 artifacts are not available")
    columns = None
    if name == "predictions_2026":
        columns = [
            "forecast_id",
            "forecast_issued_at",
            "delivery_start",
            "target_observed_at",
            "M04",
            "A_ridge",
            "M08",
            "M10",
            "M12",
            *(f"M06_{name}" for name in EXPERT_NAMES),
            *(f"P6_{name}_prediction" for name in EXPERT_NAMES),
        ]
    return pd.read_parquet(p, columns=columns)


@router.get("")
def metadata():
    path = PUBLIC / "study.json"
    if not path.is_file():
        return {"available": False}
    study = json.loads(path.read_text(encoding="utf-8"))
    return {
        **study,
        "available": True,
        "local_replay": (LOCAL / "predictions_2026.parquet").is_file(),
    }


@router.get("/arena")
def arena(at: str | None = None, retrospective: bool = False):
    data = _read_local("predictions_2026")
    if at is None:
        clock = data["forecast_issued_at"].iloc[-1]
    else:
        try:
            clock = pd.Timestamp(at)
            if clock.tzinfo is None:
                raise ValueError
        except ValueError as exc:
            raise HTTPException(422, "Use a timestamp with UTC offset") from exc
    index = data["forecast_issued_at"].searchsorted(clock, side="right") - 1
    if index < 0:
        raise HTTPException(422, "The clock precedes the empirical holdout")
    issue = data.iloc[index].to_dict()
    key = issue["forecast_id"]
    decisions = _read_local("decision_audit")
    weights = decisions.iloc[index].to_dict()
    if weights["forecast_id"] != key:
        raise HTTPException(500, "Empirical audit alignment failed")
    outcome = None
    if retrospective:
        paired = _read_local("selection_outcomes").iloc[index]
        if paired["forecast_id"] == key:
            outcome = paired.to_dict()
    start = max(0, index - 383)
    history = decisions.iloc[start : index + 1 : 16]
    return json_value(
        {
            "issue": issue,
            "weights": weights,
            "history": list(records(history)),
            "retrospective": outcome,
        }
    )


@router.get("/largest-errors")
def failures():
    return {"rows": [json_value(x) for x in records(_read_local("largest_errors"))]}


@lru_cache(maxsize=1)
def replay_overlay():
    files = ("predictions_2026.parquet", "selection_outcomes.parquet")
    if not all((LOCAL / name).is_file() for name in files):
        return {}, {}, None
    front = pd.read_parquet(
        LOCAL / files[0], columns=["forecast_id", "M12", "Direct_bias", "P7_direct"]
    )
    front["direct_correction"] = front.pop("Direct_bias") - front.pop("P7_direct")
    outcome = _read_local("selection_outcomes")
    issue = {row["forecast_id"]: row for row in records(front)}
    released = {row["forecast_id"]: row for row in records(outcome)}
    spike = metadata().get("target_spike_threshold")
    return issue, released, spike


@router.get("/{name}")
def table(name: str, download: bool = False, limit: int = Query(3000, ge=1, le=6000)):
    path = PUBLIC / f"{name}.csv"
    if name not in TABLES or not path.is_file():
        raise HTTPException(404, "Aggregate table is not available")
    if download:
        return FileResponse(path, filename=f"phase7-{name}.csv", media_type="text/csv")
    frame = pd.read_csv(path, encoding="utf-8-sig")
    return {"rows": [json_value(x) for x in records(frame.head(limit))], "total": len(frame)}
