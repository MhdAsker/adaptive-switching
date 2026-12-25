"""Adapt Phase 3 and Phase 4 artifacts to a causal presentation timeline."""

from __future__ import annotations

import json
from bisect import bisect_left, bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from electricity_moe.models.sample_weighting import EXPERT_NAMES

POLICIES = {
    "B12": ("Combined hard", "T09"),
    "B13": ("Combined soft", "T10"),
    "B14": ("Drift-aware hard", "T11"),
    "B15": ("Drift-aware soft", "T11"),
}
SOFT = {"B10", "B11", "B13", "B15", "hedge"}
TRADING_NAMES = {
    "T01": "Idle",
    "T02": "Day-ahead",
    "T03": "Persistence",
    "T04": "Static XGBoost",
    "T05": "Best static expert",
    "T06": "Equal-weight",
    "T07": "Error-only",
    "T08": "Fundamental-only",
    "T09": "Hard adaptive",
    "T10": "Soft adaptive",
    "T11": "Drift-aware",
    "T12": "Perfect foresight",
}
MARKET_FIELDS = (
    "wind_forecast_mw",
    "solar_forecast_mw",
    "load_forecast_mw",
    "residual_load_mw",
    "price_volatility",
    "wind_penetration",
    "solar_penetration",
    "supply_margin_mw",
    "price_change_60m",
    "day_ahead_prediction",
    "persistence_prediction",
    "full_xgboost_prediction",
    "wind_speed_ms",
    "temperature_c",
    "shortwave_radiation_wm2",
    "cloud_cover_pct",
    "auction_price_change_60m",
)


def json_value(value):
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [json_value(x) for x in value]
    if isinstance(value, np.generic):
        return json_value(value.item())
    if pd.isna(value):
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def timestamp(value) -> int:
    date = pd.Timestamp(value)
    if pd.isna(date) or date.tzinfo is None:
        raise ValueError("replay timestamps require explicit offsets")
    return int(date.timestamp() * 1000)


def records(frame: pd.DataFrame | None):
    if frame is not None and not frame.empty:
        yield from frame.to_dict("records")


def decoded(value):
    if isinstance(value, str) and value.startswith(("[", "{")):
        return json.loads(value)
    return json_value(value)


def parquet_folder(root: Path, names: Iterable[str]) -> dict[str, pd.DataFrame]:
    return {
        name: pd.read_parquet(root / f"{name}.parquet")
        for name in names
        if (root / f"{name}.parquet").is_file()
    }


@dataclass(frozen=True)
class Event:
    at: int
    priority: int
    kind: str
    data: dict

    def public(self, sequence):
        data = self.data
        if "audit" in data:
            data = {**data, "audit": {key: decoded(value) for key, value in data["audit"].items()}}
        return {"seq": sequence, "at": self.at, "kind": self.kind, "data": data}


class Timeline:
    def __init__(self, events: list[Event], metadata: dict):
        self.events = sorted(events, key=lambda x: (x.at, x.priority))
        if not self.events:
            raise ValueError("run has no replay events")
        self.times = [event.at for event in self.events]
        self.metadata = metadata
        self.jumps = {
            "decision": [e.at for e in self.events if e.kind == "decision"],
            "switch": [e.at for e in self.events if e.kind == "switch"],
            "drift": [e.at for e in self.events if e.kind == "drift"],
            "trade": [e.at for e in self.events if e.kind == "fill" and e.data.get("mwh", 0) > 0],
            "negative": [
                e.at for e in self.events if e.kind == "outcome" and (e.data.get("price") or 0) < 0
            ],
            "spike": [
                e.at for e in self.events if e.kind == "outcome" and e.data.get("price_spike")
            ],
            "major_error": [
                e.at
                for e in self.events
                if e.kind == "outcome" and (e.data.get("policy_absolute_error") or 0) >= 100
            ],
            **{
                f"regime:{name}": [
                    e.at for e in self.events if e.kind == "regime" and e.data["regime"] == name
                ]
                for name in EXPERT_NAMES
            },
        }
        self.transitions = sorted(set(self.jumps["switch"] + self.jumps["drift"]))
        self.latest: dict[tuple, list[tuple[int, int]]] = {}
        for i, event in enumerate(self.events):
            if event.kind in {
                "decision",
                "battery",
                "pnl",
                "outcome",
                "optimizer",
                "order",
                "fill",
                "commitment",
            }:
                key = event.kind, event.data.get("strategy")
                self.latest.setdefault(key, []).append((event.at, i))

    def describe(self):
        return {
            **self.metadata,
            "start": self.times[0],
            "end": self.times[-1],
            "event_count": len(self.events),
        }

    def clamp(self, at):
        return min(self.times[-1], max(self.times[0], int(at)))

    def seek(self, at):
        at = self.clamp(at)
        end = bisect_right(self.times, at)
        start = max(0, end - 1200)
        anchors = []
        for indices in self.latest.values():
            j = bisect_right(indices, (at, len(self.events))) - 1
            if j >= 0 and indices[j][1] < start:
                anchors.append(indices[j][1])
        ids = sorted(set(anchors)) + list(range(start, end))
        history = []
        for (kind, _), indices in self.latest.items():
            if kind != "pnl":
                continue
            j = bisect_left(indices, (self.times[start], start))
            for _, i in indices[: j : max(1, (j + 239) // 240)]:
                history.append(self.events[i].public(i))
        return {
            "type": "snapshot",
            "at": at,
            "cursor": end,
            "events": [self.events[i].public(i) for i in ids],
            "history": sorted(history, key=lambda row: row["seq"]),
        }

    def advance(self, after, at, presentation_from=None):
        at = self.clamp(at)
        pause = False
        if presentation_from is not None:
            origin = int(presentation_from)
            pending_at_origin = 0 <= after < len(self.times) and self.times[after] == origin
            search = bisect_left if pending_at_origin else bisect_right
            index = search(self.transitions, origin)
            if index < len(self.transitions) and self.transitions[index] <= at:
                at = self.transitions[index]
                pause = True
        end = bisect_right(self.times, at)
        if not 0 <= after <= end:
            return self.seek(at)
        stop = min(end, after + 400)
        return {
            "type": "delta",
            "cursor": stop,
            "at": at if stop == end else self.times[stop - 1],
            "events": [self.events[i].public(i) for i in range(after, stop)],
            "more": stop < end,
            "presentation_pause": pause and stop == end,
        }

    def jump(self, kind, after, at, until=None):
        index = self.jumps[kind]
        target = bisect_right(index, at)
        if target >= len(index) or (until is not None and index[target] > int(until)):
            return {"type": "delta", "at": at, "cursor": after, "events": [], "no_next": True}
        destination = index[target]
        if kind == "decision" and bisect_right(self.times, destination) - after <= 400:
            return self.advance(after, destination)
        return self.seek(destination)

    def cases(self):
        lookup = {
            "switch": ("Model handover", "The recorded forecast driver changed."),
            "drift": ("Forecast error drift", "The recorded detector entered its alert period."),
        }
        cases = []
        for kind, (title, description) in lookup.items():
            if self.jumps[kind]:
                cases.append(
                    {
                        "kind": kind,
                        "title": title,
                        "description": description,
                        "at": self.jumps[kind][0],
                    }
                )
        decisions = [e for e in self.events if e.kind == "decision"]
        for field, title in (
            ("wind_forecast_mw", "Rapid wind forecast change"),
            ("solar_forecast_mw", "Rapid solar forecast change"),
        ):
            swings = []
            for first, second in pairwise(decisions):
                old = first.data.get("market", {}).get(field)
                new = second.data.get("market", {}).get(field)
                if old is not None and new is not None and 0 < second.at - first.at <= 1800000:
                    swings.append((abs(new - old), second.at))
            if swings and max(swings)[0] > 0:
                cases.append(
                    {
                        "kind": field,
                        "title": title,
                        "description": "Largest change between consecutive issued forecasts.",
                        "at": max(swings)[1],
                    }
                )
        if decisions:
            peak = max(decisions, key=lambda e: e.data.get("disagreement") or 0)
            cases.append(
                {
                    "kind": "disagreement",
                    "title": "Expert disagreement",
                    "description": "Largest dispersion across the available expert forecasts.",
                    "at": peak.at,
                }
            )
        markets = [e for e in self.events if e.kind == "outcome"]
        negatives = [e for e in markets if e.data["price"] < 0]
        if negatives:
            cases.append(
                {
                    "kind": "negative",
                    "title": "Negative-price interval",
                    "description": "First below-zero outcome after release.",
                    "at": negatives[0].at,
                }
            )
        if markets:
            extreme = max(markets, key=lambda e: abs(e.data["price"]))
            cases.append(
                {
                    "kind": "extreme",
                    "title": "Extreme observed price",
                    "description": "Largest absolute target price in this run.",
                    "at": extreme.at,
                }
            )
        estimates = {e.data["forecast_id"]: e for e in decisions}
        comparisons = []
        for e in markets:
            d = estimates.get(e.data["forecast_id"])
            if d and d.data.get("prediction") is not None and d.data.get("static") is not None:
                y = e.data["price"]
                loss = abs(y - d.data["prediction"]) - abs(y - d.data["static"])
                comparisons.append((loss, e.at))
        if comparisons:
            for name, result in (
                ("Static outperforms", max(comparisons)),
                ("Adaptive outperforms", min(comparisons)),
            ):
                loss, at = result
                if (name.startswith("Static") and loss > 0) or (
                    name.startswith("Adaptive") and loss < 0
                ):
                    cases.append(
                        {
                            "kind": name.lower().replace(" ", "_"),
                            "title": name,
                            "description": "Largest paired absolute-error difference.",
                            "at": at,
                        }
                    )
        return sorted(cases, key=lambda row: row["at"])


def _event(value, priority, kind, data):
    return Event(timestamp(value), priority, kind, json_value(data))


def build_timeline(forecasts, trading, policy, metadata, *, phase7=None):
    events: list[Event] = []
    phase7_issued, phase7_released, spike = phase7 or ({}, {}, None)
    inputs = {row["forecast_id"]: row for row in records(forecasts.get("inputs"))}
    forecast_rows = forecasts["forecasts"]
    issued = {
        row["forecast_id"]: row
        for row in records(forecast_rows.loc[forecast_rows["strategy_id"].eq(policy)])
    }
    release = {}
    maturity = {}
    for row in records(forecasts.get("outcomes")):
        match = inputs.get(row["forecast_id"]) or issued.get(row["forecast_id"])
        if not match or json_value(row.get("actual_price")) is None:
            continue
        at = timestamp(row["target_observed_at"])
        if at <= timestamp(match["forecast_issued_at"]):
            raise ValueError("outcome does not follow issuance")
        if row["forecast_id"] in release:
            raise ValueError("duplicate outcome in artifact")
        release[row["forecast_id"]] = at
        maturity[timestamp(match["delivery_start"])] = at
        issued_value = json_value(issued.get(row["forecast_id"], {}).get("predicted_price_eur_mwh"))
        realized = row["actual_price"]
        selection = phase7_released.get(row["forecast_id"])
        events.append(
            _event(
                row["target_observed_at"],
                0,
                "outcome",
                {
                    "forecast_id": row["forecast_id"],
                    "delivery": timestamp(match["delivery_start"]),
                    "price": realized,
                    "price_spike": spike is not None and realized >= spike,
                    "policy_absolute_error": None
                    if issued_value is None
                    else abs(realized - issued_value),
                    "phase6_hard_evaluation": selection,
                    "availability_delay_minutes": (at - timestamp(match["delivery_start"])) / 60000,
                    "expert_errors": decoded(row.get("expert_errors")),
                },
            )
        )
    prev_regime = None
    prev_driver = None
    prev_correction = None
    was_drift = False
    audit = forecasts["decisions"]
    matching = audit.loc[audit["strategy_id"].eq(policy)].sort_values("forecast_issued_at")
    for row in records(matching):
        key = row["forecast_id"]
        prediction = issued.get(key)
        if prediction is None:
            continue
        at = max(pd.Timestamp(prediction["available_at"]), pd.Timestamp(row["forecast_issued_at"]))
        metrics = {
            k: row[k]
            for k in (
                "performance_state",
                "rolling_expert_errors",
                "ewma_expert_errors",
                "historical_performance_priors",
                "fundamental_gating_scores",
                "combined_expert_scores",
                "hard_switching_penalties",
                "drift_detector_state",
            )
            if k in row
        }
        metrics.update(
            {
                k: json_value(row.get(k))
                for k in (
                    "hysteresis_threshold",
                    "error_scale",
                    "score_gain_from_error",
                    "score_gain_from_relevance",
                )
            }
        )
        relevance = decoded(row.get("regime_relevance_scores")) or [None] * 5
        dominant = max(range(5), key=lambda k: -1 if relevance[k] is None else relevance[k])
        regime = EXPERT_NAMES[dominant] if relevance[dominant] is not None else None
        source = inputs.get(key, {})
        values = decoded(row.get("expert_predictions")) or [None] * 5
        valid = [item for item in values if item is not None]
        drift = bool(row.get("drift_alert", False))
        candidate = json_value(row.get("selected_expert"))
        previous = json_value(row.get("previous_expert"))
        weights = decoded(prediction.get("expert_weights")) or [None] * 5
        ranked = [n for n in range(5) if weights[n] is not None]
        leader = EXPERT_NAMES[max(ranked, key=lambda n: weights[n])] if ranked else candidate
        detail = {
            "forecast_id": key,
            "delivery": timestamp(row["delivery_start"]),
            "prediction": prediction["predicted_price_eur_mwh"],
            "phase7_forecast": phase7_issued.get(key, {}).get("M12"),
            "market": {k: source.get(k) for k in MARKET_FIELDS},
            "day_ahead": source.get("day_ahead_prediction"),
            "static": source.get("full_xgboost_prediction"),
            "reference": prediction.get("observable_reference_price"),
            "experts": values,
            "weights": weights,
            "relevance": relevance,
            "regime": regime,
            "driver": leader if policy in SOFT else candidate,
            "selected": candidate,
            "previous": previous,
            "reason": row.get("switching_reason"),
            "drift": drift,
            "model_version": row.get("model_version"),
            "audit": metrics,
            "availability": {
                name: source.get(name)
                for name in (
                    "weather_initialized_at",
                    "weather_available_at",
                    "model_fitted_at",
                    "day_ahead_price_eur_mwh_available_at",
                    "observable_price_eur_mwh_available_at",
                )
                if name in source
            },
            "disagreement": float(np.std(valid)) if len(valid) > 1 else None,
            "interval": [
                prediction.get("prediction_lower_eur_mwh"),
                prediction.get("prediction_upper_eur_mwh"),
            ]
            if prediction.get("interval_validated") is True
            else None,
        }
        events.append(_event(at, 3, "decision", detail))
        correction = json_value(phase7_issued.get(key, {}).get("direct_correction"))
        if correction is not None and (
            prev_correction is None or abs(correction - prev_correction) >= 1e-4
        ):
            events.append(
                _event(
                    at,
                    4,
                    "bias",
                    {
                        "method": "Phase 7 direct-price median correction",
                        "correction_eur_mwh": correction,
                        "forecast_id": key,
                    },
                )
            )
            prev_correction = correction
        hard = policy not in SOFT
        outgoing, incoming = (previous, candidate) if hard else (prev_driver, leader)
        if outgoing and incoming and outgoing != incoming:
            events.append(
                _event(
                    at,
                    4,
                    "switch",
                    {
                        "from": outgoing,
                        "to": incoming,
                        "reason": detail["reason"] if hard else "largest_mixture_weight_changed",
                        "audit": metrics,
                        "weights": weights,
                        "hard": hard,
                    },
                )
            )
        if regime and regime != prev_regime:
            events.append(
                _event(
                    at,
                    4,
                    "regime",
                    {"regime": regime, "previous": prev_regime, "score": relevance[dominant]},
                )
            )
        if drift and not was_drift:
            events.append(
                _event(at, 4, "drift", {"detector": decoded(metrics.get("drift_detector_state"))})
            )
        prev_regime, was_drift = regime, drift
        prev_driver = detail["driver"]
    _trading_events(events, trading, maturity, metadata)
    if matching.empty:
        raise ValueError("policy has no decision audit")
    return Timeline(events, metadata)


def _trading_events(events, trading, maturity, meta):
    _, active = POLICIES.get(meta["policy"], ("", None))
    if active == "T11" and meta.get("drift_stream") != meta["policy"]:
        active = "T13" if meta.get("alternate_drift_stream") == meta["policy"] else None
    dispatch = trading.get("dispatch")
    if dispatch is None or dispatch.empty or active not in set(dispatch["strategy"]):
        active = None
    meta["active_trading"] = active
    by_id = {}
    for order in records(trading.get("orders")):
        if order["strategy"] != active:
            continue
        by_id[order["id"]] = timestamp(order["submitted_at"])
        events.append(_event(order["submitted_at"], 6, "order", order))
    for fill in records(trading.get("order_events")):
        if fill["strategy"] == active:
            priority = 7 if timestamp(fill["executed_at"]) == by_id.get(fill["order_id"]) else 2
            events.append(_event(fill["executed_at"], priority, "fill", fill))
    for solver in records(trading.get("solver")):
        if solver["strategy"] == active and pd.notna(solver.get("decision_at")):
            events.append(_event(solver["decision_at"], 5, "optimizer", solver))
    for row in records(trading.get("commitments")):
        if row["strategy"] == active:
            priority = 8 if timestamp(row["executed_at"]) == by_id.get(row["order_id"]) else 2
            events.append(_event(row["executed_at"], priority, "commitment", row))
    tracks = []
    for row in records(trading.get("dispatch")):
        close = timestamp(row["delivery_end"])
        if row["strategy"] == active:
            physical = {
                name: row.get(name)
                for name in (
                    "delivery_start",
                    "delivery_end",
                    "energy_start",
                    "energy_end",
                    "charge_mw",
                    "discharge_mw",
                    "charge_mwh",
                    "discharge_mwh",
                    "committed_mw",
                    "loss_mwh",
                )
            }
            events.append(_event(row["delivery_end"], 1, "battery", physical))
        proxy = row.get("basis") in {"index_proxy", "oracle_index_bound"}
        observed = maturity.get(timestamp(row["delivery_start"]))
        # A historical proxy needs an explicit link to the released index.
        if proxy and (not meta.get("proxy_maturity_verified") or observed is None):
            continue
        at = max(close, observed) if proxy else close
        tracks.append((at, row))
    totals: dict[str, dict] = {}
    daily: dict[tuple[str, str], float] = {}
    for at, row in sorted(tracks, key=lambda pair: pair[0]):
        key = row["strategy"]
        info = totals.setdefault(
            key,
            {
                "total": 0.0,
                "daily": 0.0,
                "fees": 0.0,
                "degradation": 0.0,
                "cycles": 0.0,
                "peak": 0.0,
                "drawdown": 0.0,
                "day": None,
            },
        )
        day = pd.Timestamp(row["delivery_start"]).tz_convert("Europe/Berlin").date().isoformat()
        profit = row["profit_eur"]
        info["total"] += profit
        daily[key, day] = daily.get((key, day), 0.0) + profit
        info["day"], info["daily"] = day, daily[key, day]
        info["fees"] += row["fees_eur"]
        info["degradation"] += row["degradation_eur"]
        info["cycles"] += row["throughput_mwh"] / (2 * meta["capacity"])
        info["peak"] = max(info["peak"], info["total"])
        info["drawdown"] = max(info["drawdown"], info["peak"] - info["total"])
        events.append(Event(at, 2, "pnl", {"strategy": key, "profit": profit, **info}))
