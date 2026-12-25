"""Replay immutable expert forecasts and release feedback at the simulated clock."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from electricity_moe.data.errors import DataContractError, FutureInformationError
from electricity_moe.models.sample_weighting import EXPERT_NAMES
from electricity_moe.online.drift_detection import CUSUM
from electricity_moe.online.event_queue import ForecastEvent, OutcomeEvent, event_batches
from electricity_moe.online.hard_selector import select_expert
from electricity_moe.online.soft_mixture import hedge_update, mixture_weights
from electricity_moe.online.state import (
    MARKET_TZ,
    UNIFORM,
    EngineState,
    OnlineConfig,
    Prior,
    SwitchState,
)
from electricity_moe.regimes.gating import fundamental_gating


class OnlineEngine:
    def __init__(
        self,
        config: OnlineConfig,
        prior: Prior | None = None,
        state: EngineState | None = None,
    ) -> None:
        self.config = config
        self.prior = prior if prior is not None else Prior()
        self.state = state if state is not None else EngineState()
        self.version = hashlib.sha256(config.model_dump_json().encode()).hexdigest()[:16]

    def save(self, path: Path) -> None:
        """Store the resumable state without modifying logs already delivered by the engine."""
        payload = {
            "schema": 1,
            "config": self.config.model_dump(mode="json"),
            "prior": self.prior.model_dump(mode="json"),
            "state": self.state.model_dump(mode="json"),
        }
        with path.with_suffix(path.suffix + ".tmp").open("x", encoding="utf-8") as file:
            json.dump(payload, file, allow_nan=False)
        path.with_suffix(path.suffix + ".tmp").replace(path)

    @classmethod
    def load(cls, path: Path) -> OnlineEngine:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["schema"] != 1:
            raise DataContractError("unsupported online checkpoint version")
        return cls(
            OnlineConfig.model_validate(payload["config"]),
            Prior.model_validate(payload["prior"]),
            EngineState.model_validate(payload["state"]),
        )

    def replay(self, events: Iterable[ForecastEvent | OutcomeEvent]):
        for at, batch in event_batches(events):
            yield from self.advance(at, batch)

    def advance(self, at: datetime, events: Iterable[ForecastEvent | OutcomeEvent]):
        batch = tuple(events)
        if at.tzinfo is None or at.utcoffset() is None or any(e.at != at for e in batch):
            raise FutureInformationError("event timestamps must equal the aware processing clock")
        if self.state.clock is not None and at <= self.state.clock:
            raise DataContractError("submit each timestamp exactly once, in chronological order")
        if self.prior.available_before is not None and at < self.prior.available_before:
            raise FutureInformationError("historical prior is ahead of the processing clock")
        issues = sorted(
            (e for e in batch if isinstance(e, ForecastEvent)), key=lambda e: e.forecast_id
        )
        outcomes = sorted(
            (e for e in batch if isinstance(e, OutcomeEvent)), key=lambda e: e.forecast_id
        )
        self._validate_batch(at, issues, outcomes)
        self.state.clock = at
        day = at.astimezone(MARKET_TZ).date().isoformat()
        if self.config.daily_reset and self.state.day not in (None, day):
            # Keep outstanding forecasts, resolution identities and chronology.
            self.state.tracker = type(self.state.tracker)()
            self.state.drift = type(self.state.drift)()
            self.state.hedge = UNIFORM
            self.state.streams.clear()
        self.state.day = day
        feedback = self._observe(at, outcomes)
        decisions = [self._issue(event) for event in issues]
        return [*feedback, *decisions]

    def _validate_batch(self, at, issues, outcomes) -> None:
        pending, resolved = self.state.pending, self.state.resolved
        seen = set()
        for event in (*outcomes, *issues):
            key = event.forecast_id
            if key in seen or key in resolved:
                raise DataContractError(f"duplicate event for {key}")
            seen.add(key)
            if isinstance(event, OutcomeEvent):
                if key not in pending:
                    raise DataContractError(f"feedback has no previously issued forecast: {key}")
                if at <= pending[key].at or at < pending[key].earliest_feedback:
                    raise FutureInformationError(f"feedback precedes target maturity for {key}")
            elif key in pending:
                raise DataContractError(f"duplicate issuance for {key}")

    def _active_drift(self, at: datetime) -> bool:
        drift = self.state.drift
        # Error-triggered actions use outcome evidence. Covariate alerts are diagnostic.
        return any(
            detector.last_alert is not None
            and at - detector.last_alert < timedelta(hours=self.config.drift_hours)
            for detector in (drift.performance, drift.residual)
        )

    def _observe(self, at, outcomes) -> list[dict]:
        if not outcomes:
            return []
        cfg = self.config
        state = self.state
        pairs = [(state.pending[o.forecast_id], o) for o in outcomes]
        scale = state.tracker.scale(at, cfg.window_hours, cfg.window_count, self.prior.scale)
        parsed = []
        for event, outcome in pairs:
            errors = np.array(
                [
                    np.nan if outcome.actual is None or p is None else outcome.actual - p
                    for p in event.predictions
                ]
            )
            options = {
                "threshold": cfg.drift_threshold,
                "slack": cfg.drift_slack,
                "warmup": cfg.drift_warmup,
            }
            for name, error in zip(EXPERT_NAMES, errors, strict=True):
                if np.isfinite(error):
                    detector = state.drift.expert_degradation.setdefault(name, CUSUM())
                    detector.update(float(abs(error) / scale), at, **options)
            if np.isfinite(errors).all():
                state.drift.performance.update(
                    float(np.median(np.abs(errors)) / scale), at, **options
                )
                state.drift.residual.update(float(np.median(errors) / scale), at, **options)
            faster = cfg.drift_response and self._active_drift(at)
            state.hedge = tuple(
                hedge_update(
                    np.asarray(state.hedge),
                    errors,
                    scale,
                    cfg.learning_rate * (2 if faster else 1),
                    cfg.fixed_share,
                )
            )
            del state.pending[event.forecast_id]
            state.resolved.add(event.forecast_id)
            parsed.append(
                {
                    "kind": "outcome",
                    "forecast_id": outcome.forecast_id,
                    "target_observed_at": at,
                    "actual_price": outcome.actual,
                    "expert_errors": [float(x) if np.isfinite(x) else None for x in errors],
                }
            )
        faster = cfg.drift_response and self._active_drift(at)
        state.tracker.update(
            pairs,
            alpha=min(1.0, cfg.ewma_alpha * (2 if faster else 1)),
            tau_hours=cfg.ewma_tau_hours / (2 if faster else 1) if cfg.ewma_tau_hours else None,
            max_count=cfg.history_cap,
        )
        return parsed

    def _issue(self, event: ForecastEvent) -> dict:
        at = event.at
        cfg, state = self.config, self.state
        stream = state.streams.setdefault(event.stream_id, SwitchState())
        covariate_alerts = []
        for name, value in zip(EXPERT_NAMES, event.relevance, strict=True):
            if value is not None and state.drift.covariates.setdefault(name, CUSUM()).update(
                value,
                at,
                threshold=cfg.drift_threshold / 4,
                slack=cfg.drift_slack / 4,
                warmup=cfg.drift_warmup,
            ):
                covariate_alerts.append(name)
        alert = self._active_drift(at)
        faster = alert and cfg.drift_response
        hours = cfg.window_hours / (2 if faster else 1) if cfg.window_hours else None
        count = max(1, cfg.window_count // (2 if faster else 1)) if cfg.window_count else None
        snapshot = state.tracker.snapshot(at, hours, count)
        scale = state.tracker.scale(at, hours, count, self.prior.scale)
        prior = self.prior.losses(event, cfg.prior)
        recent = np.array([row["count"] for row in snapshot], dtype=float)
        rho = np.divide(
            recent,
            recent + cfg.prior_strength,
            out=np.zeros_like(recent),
            where=(recent + cfg.prior_strength) > 0,
        )
        if not cfg.recent_error:
            rho[:] = 0.0
        measure = "ewma" if cfg.loss == "ewma" else "mae"
        loss = np.array(
            [
                p if row[measure] is None else row[measure]
                for p, row in zip(prior, snapshot, strict=True)
            ]
        )
        gate = fundamental_gating(event.relevance, cfg.gate_temperature)
        error_term = -cfg.performance * (rho * loss + (1 - rho) * prior) / scale
        gate_term = cfg.fundamental * np.log(np.maximum(gate, 1e-300))
        score = error_term + gate_term
        forecasts = np.array(event.predictions, dtype=float)
        available = np.isfinite(forecasts)
        previous = stream.incumbent
        held = stream.since is None or at - stream.since >= timedelta(minutes=cfg.holding_minutes)
        hysteresis = cfg.hysteresis / (2 if faster else 1)
        choice, reason, costs = select_expert(
            score,
            available,
            previous,
            penalty=cfg.penalty,
            hysteresis=hysteresis,
            min_hold_met=held,
            drift=faster,
        )
        soft_score = (
            score
            if cfg.soft_method == "score"
            else (cfg.performance * np.log(np.maximum(state.hedge, 1e-300)) + gate_term)
        )
        previous_weights = np.asarray(stream.weights) if stream.weights is not None else None
        weights = mixture_weights(
            soft_score,
            available,
            previous_weights,
            temperature=cfg.weight_temperature,
            smoothing=min(1, cfg.smoothing * (2 if faster else 1)),
            floor=cfg.floor,
        )
        if choice is not None:
            if choice != previous:
                stream.since = at
            stream.incumbent = choice
            stream.weights = tuple(weights)
        state.pending[event.forecast_id] = event
        delta_error = (
            None
            if previous is None or choice is None
            else float(error_term[choice] - error_term[previous])
        )
        delta_gate = (
            None
            if previous is None or choice is None
            else float(gate_term[choice] - gate_term[previous])
        )
        return {
            "kind": "decision",
            "forecast_id": event.forecast_id,
            "forecast_issued_at": at,
            "delivery_start": event.delivery_start,
            "delivery_end": event.delivery_end,
            "forecast_horizon_minutes": event.horizon_minutes,
            "stream_id": event.stream_id,
            "observable_reference_price": event.reference,
            "model_version": event.model_version,
            "configuration_version": self.version,
            "expert_predictions": list(event.predictions),
            "previous_expert": EXPERT_NAMES[previous] if previous is not None else None,
            "selected_expert": EXPERT_NAMES[choice] if choice is not None else None,
            "rolling_expert_errors": [x["mae"] for x in snapshot],
            "ewma_expert_errors": [x["ewma"] for x in snapshot],
            "performance_state": snapshot,
            "historical_performance_priors": prior.tolist(),
            "error_scale": scale,
            "regime_relevance_scores": list(event.relevance),
            "fundamental_gating_scores": gate.tolist(),
            "combined_expert_scores": score.tolist(),
            "hard_switching_penalties": costs.tolist(),
            "hysteresis_threshold": hysteresis,
            "soft_expert_weights": weights.tolist(),
            "hedge_weights": list(state.hedge),
            "drift_detector_state": state.drift.model_dump(mode="json"),
            "drift_alert": alert,
            "drift_response_active": faster,
            "covariate_alerts": covariate_alerts,
            "switching_reason": reason,
            "score_gain_from_error": delta_error,
            "score_gain_from_relevance": delta_gate,
            "final_hard_prediction": None if choice is None else float(forecasts[choice]),
            "final_soft_prediction": float(weights[available] @ forecasts[available])
            if available.any()
            else None,
            "weight_turnover": float(0.5 * np.abs(weights - previous_weights).sum())
            if previous_weights is not None and available.any()
            else None,
            "weight_entropy": float(-np.sum(weights * np.log(np.maximum(weights, 1e-300))))
            if available.any()
            else None,
        }


def explain_decision(row: dict) -> str:
    choice = row["selected_expert"]
    reason = row["switching_reason"].replace("_", " ")
    if choice is None or row["score_gain_from_error"] is None:
        return f"{choice or 'No expert'} ({reason})."
    return (
        f"{choice} ({reason}). Relative to the incumbent, its performance contribution changed "
        f"by {row['score_gain_from_error']:+.3f} and its relevance contribution changed by "
        f"{row['score_gain_from_relevance']:+.3f}. "
        f"Hysteresis was {row['hysteresis_threshold']:.3f}."
    )
