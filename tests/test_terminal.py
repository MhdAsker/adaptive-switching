import json

import pandas as pd
import pytest

from electricity_moe.terminal.replay import Event, Timeline, build_timeline, timestamp


def tiny_run():
    issued = pd.Timestamp("2025-11-19 08:00Z")
    delivery = issued + pd.Timedelta(hours=1)
    observed = delivery + pd.Timedelta(minutes=20)
    common = {
        "forecast_id": "f1",
        "strategy_id": "B12",
        "forecast_issued_at": issued,
        "delivery_start": delivery,
    }
    forecasts = {
        "forecasts": pd.DataFrame(
            [{**common, "available_at": issued, "predicted_price_eur_mwh": 40}]
        ),
        "decisions": pd.DataFrame([{**common, "rolling_expert_errors": "[2.5, 3.0]"}]),
        "outcomes": pd.DataFrame(
            [{"forecast_id": "f1", "target_observed_at": observed, "actual_price": 31}]
        ),
    }
    trading = {
        "dispatch": pd.DataFrame(
            [
                {
                    "strategy": "T09",
                    "basis": "index_proxy",
                    "delivery_start": delivery,
                    "delivery_end": delivery + pd.Timedelta(minutes=15),
                    "energy_end": 1.0,
                    "actual_price": 31,
                    "profit_eur": 25.0,
                    "fees_eur": 1.0,
                    "degradation_eur": 2.0,
                    "throughput_mwh": 0.25,
                }
            ]
        )
    }
    return issued, observed, forecasts, trading


def test_proxy_only_posts_after_verified_outcome_and_rewind_removes_it():
    issued, observed, forecasts, trading = tiny_run()
    before_release = timestamp(observed) - 1
    meta = {"policy": "B12", "capacity": 2}
    unverified = build_timeline(forecasts, trading, "B12", meta.copy())
    verified = build_timeline(forecasts, trading, "B12", {**meta, "proxy_maturity_verified": True})
    assert [row["kind"] for row in unverified.seek(timestamp(observed))["events"]] == [
        "decision",
        "battery",
        "outcome",
    ]
    ending = verified.seek(timestamp(observed))["events"]
    assert ending[-2]["kind"] == "outcome"
    assert ending[-1]["kind"] == "pnl"
    assert ending[-1]["data"]["total"] == 25
    rewound = verified.seek(before_release)["events"]
    assert [event["kind"] for event in rewound] == ["decision", "battery"]
    assert "actual_price" not in rewound[-1]["data"]
    assert "profit_eur" not in rewound[-1]["data"]
    assert verified.seek(timestamp(issued))["cursor"] == 1
    json.dumps(ending, allow_nan=False)


def test_batched_events_preserve_order_and_presentation_stops_exactly():
    events = [Event(1000, 0, "decision", {}), Event(1010, 4, "switch", {})]
    events += [Event(1010, 3, "decision", {"i": i}) for i in range(805)]
    events += [Event(1020, 0, "outcome", {})]
    replay = Timeline(events, {})
    assert replay.jump("switch", 1, 1000, 1009)["no_next"]
    first = replay.advance(1, 1020, 1000)
    second = replay.advance(first["cursor"], 1020, first["at"])
    third = replay.advance(second["cursor"], 1020, second["at"])
    resumed = replay.advance(third["cursor"], 1020, 1010)
    assert first["more"] and second["more"]
    assert not first["presentation_pause"] and third["presentation_pause"]
    assert first["at"] == second["at"] == third["at"] == 1010
    assert third["events"][-1]["kind"] == "switch"
    assert resumed["events"][0]["kind"] == "outcome"
    ids = [e["seq"] for reply in (first, second, third, resumed) for e in reply["events"]]
    assert ids == list(range(1, len(events)))


def test_registered_historical_replay_and_csv_evidence_tags(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from electricity_moe.terminal import api

    issued, observed, forecasts, _ = tiny_run()
    for name, frame in forecasts.items():
        frame.to_parquet(tmp_path / f"{name}.parquet")
    pd.DataFrame([{"mae": 0.5}]).to_parquet(tmp_path / "evaluation.parquet")
    (tmp_path / "frozen.json").write_text('{"version": 1}', encoding="utf-8")
    monkeypatch.setenv("MOE_TERMINAL_PHASE3", str(tmp_path))
    monkeypatch.delenv("MOE_TERMINAL_PHASE4", raising=False)
    api.historical.cache_clear()
    api.timeline.cache_clear()
    api._bundle.cache_clear()
    try:
        client = TestClient(api.app)
        runs = client.get("/api/runs").json()["runs"]
        assert runs[1]["available"] and runs[1]["policies"] == ["B12"]
        assert not runs[2]["available"]
        export = client.get(
            "/api/research/evaluation?run=historical&battery=recorded&download=true"
        )
        assert export.status_code == 200 and "HISTORICAL REPLAY" in export.text
        with client.websocket_connect("/api/replay") as socket:
            socket.send_json(
                {
                    "op": "load",
                    "run": "historical",
                    "battery": "recorded",
                    "policy": "B12",
                    "at": timestamp(issued),
                }
            )
            frame = socket.receive_json()
            assert frame["meta"]["mode"] == "HISTORICAL REPLAY"
            assert frame["meta"]["active_trading"] is None
            assert [e["kind"] for e in frame["events"]] == ["decision"]
            assert frame["events"][0]["data"]["audit"]["rolling_expert_errors"] == [2.5, 3.0]
            socket.send_json({"op": "advance", "at": timestamp(observed), "cursor": 1})
            assert socket.receive_json()["events"][0]["data"]["price"] == 31
    finally:
        api.historical.cache_clear()
        api.timeline.cache_clear()
        api._bundle.cache_clear()
