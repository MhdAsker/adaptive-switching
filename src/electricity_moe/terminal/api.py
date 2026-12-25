"""Local FastAPI service for registered runs, WebSocket replay, and scientific exports."""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from electricity_moe.terminal.demo import BATTERIES, DEMO_SEED
from electricity_moe.terminal.demo_cache import demo_bundle
from electricity_moe.terminal.lab import replay_overlay
from electricity_moe.terminal.lab import router as lab_router
from electricity_moe.terminal.replay import (
    POLICIES,
    build_timeline,
    json_value,
    parquet_folder,
    records,
)

ROOT = Path(__file__).resolve().parents[3]
ANALYSIS = {
    "evaluation": "Forecast accuracy",
    "monthly": "Monthly forecast results and rank metrics",
    "matched_auction": "Matched day-ahead forecast comparison",
    "matched_auction_tests": "Exploratory paired day-ahead tests",
    "model_selection": "Development model selection",
    "shap_summary": "Expert specialization and SHAP",
    "behavior": "Regimes and expert behavior",
    "statistical_tests": "Statistical significance",
    "drift_event_study": "Concept drift",
    "sensitivity": "Switching sensitivity",
    "ablations": "Forecast ablations",
    "summary": "Battery economics",
    "economic_tests": "Paired economic tests",
    "regime_economics": "Regime economics",
    "economic_sensitivity": "Battery sensitivity",
    "break_even": "Break-even scenarios",
    "coverage": "Data quality and strategy coverage",
}
app = FastAPI(title="Gridpulse research terminal")
app.include_router(lab_router)


def _receipt(path: Path, names: tuple[str, ...]) -> dict:
    for name in names:
        candidate = path / name
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8"))
    return {}


@lru_cache(maxsize=1)
def historical():
    configured = os.getenv("MOE_TERMINAL_PHASE3")
    phase3 = Path(configured) if configured else ROOT / "artifacts" / "phase6" / "idaep" / "final"
    if not phase3.is_dir():
        return None
    forecast = parquet_folder(phase3, ("forecasts", "outcomes", "inputs", *ANALYSIS))
    audit_path = phase3 / "decisions.parquet"
    receipt = _receipt(phase3, ("final_run.json", "frozen.json"))
    if not receipt or not {"forecasts", "outcomes"} <= set(forecast) or not audit_path.is_file():
        return None
    forecast["decisions"] = pd.read_parquet(audit_path, columns=["strategy_id"])
    forecast["decision_source"] = audit_path
    research = {k: v for k, v in forecast.items() if k in ANALYSIS}
    phase2 = os.getenv("MOE_TERMINAL_PHASE2")
    if phase2:
        research.update(parquet_folder(Path(phase2), ("shap_summary",)))
    trading = {}
    metadata = {}
    raw_market = os.getenv("MOE_TERMINAL_PHASE4")
    if raw_market:
        phase4 = Path(raw_market)
        info = _receipt(phase4, ("run.json",))
        with (phase3 / "forecasts.parquet").open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if info.get("forecast_sha256") == digest:
            metadata = info
            trading = parquet_folder(
                phase4,
                (
                    "orders",
                    "order_events",
                    "dispatch",
                    "commitments",
                    "solver",
                    *ANALYSIS,
                    "sensitivity",
                ),
            )
            for name in ("summary", "economic_tests", "regime_economics", "break_even", "coverage"):
                if name in trading:
                    research[name] = trading[name]
            if "sensitivity" in trading:
                research["economic_sensitivity"] = trading["sensitivity"]
    return forecast, trading, research, {"forecast": receipt, "economic": metadata}


@lru_cache(maxsize=4)
def _bundle(run: str, battery: str):
    if run == "demo" and battery in BATTERIES:
        forecast, trading, research, config = demo_bundle(battery)
        return (
            forecast,
            trading,
            research,
            {
                "mode": "DEMONSTRATION",
                "title": "Synthetic intraday scenario",
                "battery": battery,
                "capacity": config["battery"]["capacity_mwh"],
                "execution": "Illustrative index proxy",
                "drift_stream": "B14",
                "alternate_drift_stream": "B15",
                "proxy_maturity_verified": True,
                "config": config,
                "seed": DEMO_SEED,
                "provenance": (
                    "Synthetic inputs processed by the project's XGBoost, online replay "
                    "and SciPy/HiGHS battery models."
                ),
            },
        )
    if run == "historical" and battery == "recorded":
        entry = historical()
        if entry:
            forecast, trading, research, receipts = entry
            info = receipts["economic"]
            holdout = receipts["forecast"].get("holdout", {})
            idaep = holdout.get("target") == "idaep"
            config = info.get("configuration", {})
            return (
                forecast,
                trading,
                research,
                {
                    "mode": "HISTORICAL REPLAY",
                    "title": "German ID-AEP holdout" if idaep else "Registered DE-LU experiment",
                    "target_name": "ID-AEP" if idaep else "ID1",
                    "source_name": holdout.get("provider", "Registered archive"),
                    "training_end": holdout.get("train_end"),
                    "target_release_rule": holdout.get("target_release_rule"),
                    "battery": battery,
                    "capacity": config.get("battery", {}).get("capacity_mwh"),
                    "execution": holdout.get("execution")
                    or config.get("execution", {}).get("mode", "No registered execution"),
                    "drift_stream": info.get("drift_stream"),
                    "config": config,
                    "proxy_maturity_verified": info.get("market", {}).get(
                        "settlement_uses_forecast_target"
                    )
                    is True,
                    "provenance": (
                        "Netztransparenz ID-AEP, 2026 holdout with conservative delayed release."
                        if idaep
                        else "Registered Phase 3 with matching Phase 4 artifacts when available."
                    ),
                    "receipts": receipts,
                },
            )
    raise ValueError("This run or battery configuration is not registered")


@lru_cache(maxsize=16)
def timeline(run: str, policy: str, battery: str):
    if policy not in POLICIES:
        raise ValueError("Unknown replay policy")
    forecast, trading, _, meta = _bundle(run, battery)
    if "decision_source" in forecast:
        forecast = {
            **forecast,
            "decisions": pd.read_parquet(
                forecast["decision_source"], filters=[("strategy_id", "==", policy)]
            ),
        }
    phase7 = replay_overlay() if meta.get("target_name") == "ID-AEP" else ({}, {}, None)
    return build_timeline(
        forecast, trading, policy, {**meta, "policy": policy, "run": run}, phase7=phase7
    )


@app.get("/api/runs")
def runs():
    history = historical()
    options = [
        {
            "id": "demo",
            "mode": "DEMONSTRATION",
            "available": True,
            "batteries": list(BATTERIES),
            "policies": list(POLICIES),
        },
        {
            "id": "historical",
            "mode": "HISTORICAL REPLAY",
            "available": history is not None,
            "batteries": ["recorded"],
            "policies": [
                name
                for name in POLICIES
                if history is not None and name in set(history[0]["decisions"]["strategy_id"])
            ],
        },
        {"id": "live", "mode": "LIVE DATA", "available": False, "batteries": [], "policies": []},
    ]
    return {
        "runs": options,
        "policies": {k: v[0] for k, v in POLICIES.items()},
        "default_run": "historical"
        if options[1]["available"] and options[1]["policies"]
        else "demo",
    }


def _guard(func, *args):
    try:
        return func(*args)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/cases")
def cases(run: str = "demo", policy: str = "B12", battery: str = "2h"):
    replay = _guard(timeline, run, policy, battery)
    return {"scope": "Retrospective case selection", "cases": replay.cases()}


@app.get("/api/research")
def research(run: str = "demo", battery: str = "2h"):
    _, _, tables, meta = _guard(_bundle, run, battery)
    return {
        "mode": meta["mode"],
        "provenance": meta["provenance"],
        "configuration": json_value(meta.get("config")),
        "receipts": meta.get("receipts"),
        "tables": [
            {"id": k, "name": label, "rows": len(tables[k]) if k in tables else 0}
            for k, label in ANALYSIS.items()
        ],
    }


@app.get("/api/research/{name}")
def research_table(
    name: str,
    run: str = "demo",
    battery: str = "2h",
    limit: int = Query(80, ge=1, le=500),
    download: bool = False,
):
    _, _, tables, meta = _guard(_bundle, run, battery)
    if name not in ANALYSIS or name not in tables:
        raise HTTPException(404, "Research table unavailable")
    frame = tables[name]
    if download:
        # Preserve evidence type after the file is opened outside the terminal.
        export = frame.assign(terminal_evidence_mode=meta["mode"])
        return Response(
            export.to_csv(index=False),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{run}-{name}.csv"'},
        )
    return {
        "mode": meta["mode"],
        "name": ANALYSIS[name],
        "total": len(frame),
        "rows": [json_value(x) for x in records(frame.head(limit))],
    }


@app.websocket("/api/replay")
async def replay(socket: WebSocket):
    origin = socket.headers.get("origin", "")
    if (
        origin
        and origin
        not in {
            "http://127.0.0.1:8765",
            "http://localhost:8765",
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        }
        and origin != f"http://{socket.headers.get('host', '')}"
    ):
        await socket.close(code=1008)
        return
    await socket.accept()
    active = None
    try:
        while True:
            message = await socket.receive_json()
            request_id = message.get("request")
            try:
                operation = message["op"]
                if operation == "load":
                    active = await run_in_threadpool(
                        timeline,
                        message["run"],
                        message["policy"],
                        message["battery"],
                    )
                    start, end = active.times[0], active.times[-1]
                    offset_hours = 72 if active.metadata.get("target_name") == "ID-AEP" else 7
                    initial = start + min(offset_hours * 3600000, (end - start) // 3)
                    reply = {**active.seek(message.get("at", initial)), "meta": active.describe()}
                elif active is None:
                    raise ValueError("Load a replay before sending controls")
                elif operation == "seek":
                    reply = active.seek(message["at"])
                elif operation == "advance":
                    reply = active.advance(
                        int(message["cursor"]), message["at"], message.get("presentation_from")
                    )
                elif operation == "jump" and message["kind"] in active.jumps:
                    reply = active.jump(
                        message["kind"],
                        int(message["cursor"]),
                        int(message["at"]),
                        message.get("until"),
                    )
                else:
                    raise ValueError("Unknown replay request")
            except (TypeError, KeyError, ValueError, OverflowError) as exc:
                reply = {"type": "error", "message": str(exc)}
            await socket.send_json({**reply, "request": request_id})
    except WebSocketDisconnect:
        return


assets = ROOT / "terminal" / "dist"
if assets.is_dir():
    app.mount("/", StaticFiles(directory=assets, html=True), name="terminal")
