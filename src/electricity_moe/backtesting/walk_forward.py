"""Chronological Phase 3 replay of eligible Phase 2 predictions."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from electricity_moe.data.errors import DataContractError, FutureInformationError
from electricity_moe.data.time import to_utc
from electricity_moe.evaluation.expert_metrics import EXPERT_PREDICTIONS
from electricity_moe.features.expert_inputs import ISSUE
from electricity_moe.models.sample_weighting import EXPERT_NAMES
from electricity_moe.online.engine import OnlineEngine
from electricity_moe.online.event_queue import ForecastEvent, OutcomeEvent
from electricity_moe.online.state import UNIFORM, OnlineConfig, Prior

FEEDBACK = "target_observed_at"
SOURCE_BASELINES = {
    "B01": "persistence_prediction",
    "B02": "day_ahead_prediction",
    "B03": "linear_prediction",
    "B04": "full_xgboost_prediction",
}


def _nullable(value) -> float | None:
    return None if pd.isna(value) else float(value)


def _inputs(issuance: pd.DataFrame, outcomes: pd.DataFrame, end: pd.Timestamp):
    if {"actual_price", FEEDBACK, "oracle_expert", "oracle_prediction"} & set(issuance):
        raise DataContractError("use an issuance-only input table")
    predictions = issuance.copy().reset_index(drop=True)
    if predictions.empty:
        raise DataContractError("issuance table is empty")
    predictions[ISSUE] = to_utc(predictions[ISSUE])
    if predictions[ISSUE].isna().any():
        raise DataContractError("forecast issuance is missing")
    predictions = predictions.loc[predictions[ISSUE] < end].copy()
    if predictions.empty:
        raise DataContractError("no issuances before evaluation end")
    if predictions["forecast_id"].isna().any() or predictions["forecast_id"].duplicated().any():
        raise DataContractError("forecast IDs must be unique and populated")
    for column in ("delivery_start", "delivery_end", "model_fitted_at", "model_recipe_cutoff"):
        if column in predictions:
            predictions[column] = to_utc(predictions[column])
    if "available_at" in predictions:
        availability = to_utc(predictions["available_at"])
        if availability.isna().any() or (availability > predictions[ISSUE]).any():
            raise FutureInformationError("precomputed issuance rows must be available by issuance")
    if "model_fitted_at" in predictions and (
        predictions["model_fitted_at"].isna().any()
        or (predictions["model_fitted_at"] > predictions[ISSUE]).any()
    ):
        raise FutureInformationError("model fit cutoff exceeds forecast issuance or is missing")
    if "model_recipe_cutoff" in predictions:
        known = predictions["model_recipe_cutoff"].notna()
        fit = (
            predictions["model_fitted_at"]
            if "model_fitted_at" in predictions
            else predictions[ISSUE]
        )
        if (predictions.loc[known, "model_recipe_cutoff"] > fit.loc[known]).any():
            raise FutureInformationError("model recipe was selected after its fit cutoff")
    predictions = predictions.sort_values([ISSUE, "forecast_id"]).reset_index(drop=True)
    released = outcomes.loc[outcomes["forecast_id"].isin(predictions["forecast_id"])].copy()
    if not released.empty:
        released[FEEDBACK] = to_utc(released[FEEDBACK])
        if released[FEEDBACK].isna().any():
            raise DataContractError("outcome observation clocks must be present")
        released = released.loc[released[FEEDBACK] < end].copy()
        if released["forecast_id"].duplicated().any():
            raise DataContractError("duplicate eligible outcome ID")
        times = released.merge(predictions[["forecast_id", ISSUE]], on="forecast_id")
        if (times[FEEDBACK] <= times[ISSUE]).any():
            raise FutureInformationError("outcome arrives before or at its own issuance")
        if "target_window_end" in predictions:
            windows = predictions[["forecast_id", "target_window_end", "delivery_start"]].copy()
            windows["target_window_end"] = to_utc(windows["target_window_end"]).fillna(
                windows.pop("delivery_start") - pd.Timedelta(minutes=30)
            )
        else:
            # Phase 2 artifacts encode this fixed design without a separate window-end field.
            windows = predictions[["forecast_id", "delivery_start"]].copy()
            windows["target_window_end"] = windows.pop("delivery_start") - pd.Timedelta(minutes=30)
        timing = released.merge(windows, on="forecast_id")
        if (
            timing["target_window_end"].isna().any()
            or (timing[FEEDBACK] < timing["target_window_end"]).any()
        ):
            raise FutureInformationError("outcome arrives before the target window is complete")
    return predictions, released


def _events(predictions: pd.DataFrame, outcomes: pd.DataFrame):
    issuances = {
        row["forecast_id"]: ForecastEvent(
            forecast_id=row["forecast_id"],
            at=row[ISSUE],
            delivery_start=row["delivery_start"],
            delivery_end=row["delivery_end"],
            model_version=row["model_version"],
            stream_id=row.get("stream_id", "DE_LU_15m"),
            target_window_end=(
                row["target_window_end"] if pd.notna(row.get("target_window_end")) else None
            ),
            predictions=tuple(_nullable(row[c]) for c in EXPERT_PREDICTIONS),
            relevance=tuple(_nullable(row[f"{k}_relevance"]) for k in EXPERT_NAMES),
            reference=_nullable(row.get("persistence_prediction")),
        )
        for row in predictions.to_dict("records")
    }
    labels = {
        row["forecast_id"]: OutcomeEvent(
            forecast_id=row["forecast_id"], at=row[FEEDBACK], actual=_nullable(row["actual_price"])
        )
        for row in outcomes.to_dict("records")
    }
    return issuances, labels


def _static(pairs: Iterable[tuple[ForecastEvent, OutcomeEvent]]):
    complete = [
        (x.predictions, y.actual)
        for x, y in pairs
        if y.actual is not None and all(p is not None for p in x.predictions)
    ]
    if not complete:
        return None, np.asarray(UNIFORM)
    X = np.array([x for x, _ in complete], dtype=float)
    y = np.array([y for _, y in complete], dtype=float)
    best = int(np.mean(np.abs(X - y[:, None]), axis=0).argmin())
    scale = max(1.0, float(np.median(np.abs(X - y[:, None]))))
    result = minimize(
        lambda w: np.mean(np.abs(X @ w - y)) / scale + 0.001 * np.sum(w**2),
        UNIFORM,
        bounds=[(0, 1)] * len(UNIFORM),
        method="SLSQP",
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
    )
    weight = np.maximum(0, result.x) if result.success else np.array(UNIFORM)
    return best, weight / weight.sum()


def _weights_available(prior: np.ndarray, forecasts: np.ndarray) -> np.ndarray:
    mask = np.isfinite(forecasts)
    weights = np.where(mask, prior, 0)
    if weights.sum() == 0:
        weights = mask.astype(float)
    return weights / weights.sum() if weights.sum() else weights


def policies(config: OnlineConfig) -> dict[str, tuple[OnlineConfig, str]]:
    def update(**changes):
        return OnlineConfig.model_validate({**config.model_dump(), **changes})

    return {
        "B08": (update(fundamental=0, drift_response=False), "hard"),
        "B09": (update(performance=0, drift_response=False), "hard"),
        "B10": (update(fundamental=0, drift_response=False, soft_method="score"), "soft"),
        "B11": (update(performance=0, drift_response=False, soft_method="score"), "soft"),
        "B12": (update(drift_response=False), "hard"),
        "B13": (update(drift_response=False, soft_method="score"), "soft"),
        "B14": (update(drift_response=True), "hard"),
        "B15": (update(drift_response=True, soft_method="score"), "soft"),
        "hedge": (update(drift_response=False, soft_method="hedge"), "soft"),
    }


def _boundary(value: datetime) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise DataContractError("boundaries must be timezone aware")
    return stamp.tz_convert("UTC")


def walk_forward(
    issuance: pd.DataFrame,
    outcomes: pd.DataFrame,
    *,
    start: datetime,
    end: datetime,
    config: OnlineConfig,
    selected_policies: dict[str, tuple[OnlineConfig, str]] | None = None,
    frozen_static: tuple[int | None, np.ndarray] | None = None,
) -> dict[str, pd.DataFrame]:
    """Run one evaluation segment. Earlier OOS rows supply only matured priors and pending IDs."""
    start, end = _boundary(start), _boundary(end)
    if start >= end:
        raise DataContractError("evaluation start must precede its end")
    predictions, released = _inputs(issuance, outcomes, end)
    issuances, labels = _events(predictions, released)
    history = [(issuances[key], label) for key, label in labels.items() if label.at < start]
    prior = Prior.fit(history, start)
    # One shared chronological history for base and adaptive candidates.
    pending = {
        key: event
        for key, event in issuances.items()
        if event.at < start and key in labels and labels[key].at >= start
    }
    live = [event for event in issuances.values() if event.at >= start]
    if not live:
        raise DataContractError("no issuances in the evaluation segment")
    feedback = [event for event in labels.values() if event.at >= start]
    best, static_weights = frozen_static if frozen_static is not None else _static(history)
    indexed = predictions.set_index("forecast_id")
    rows = []
    for event in live:
        details = indexed.loc[event.forecast_id]
        for b, column in SOURCE_BASELINES.items():
            rows.append(_export(event, b, _nullable(details.get(column)), None, None))
        p = np.array(event.predictions, dtype=float)
        rows.append(
            _export(
                event,
                "B05",
                None if best is None else event.predictions[best],
                EXPERT_NAMES[best] if best is not None else None,
                None,
            )
        )
        for strategy, prior_weight in (("B06", np.array(UNIFORM)), ("B07", static_weights)):
            w = _weights_available(prior_weight, p)
            rows.append(
                _export(
                    event, strategy, float(np.nansum(p * w)) if w.any() else None, None, w.tolist()
                )
            )
    decisions, feedback_log, runtime = [], [], []
    for number, (name, (settings, kind)) in enumerate(
        (selected_policies or policies(config)).items()
    ):
        timer = perf_counter()
        engine = OnlineEngine(settings, prior)
        engine.state.pending.update(pending)
        for record in engine.replay([*live, *feedback]):
            key = record["forecast_id"]
            if record["kind"] == "outcome":
                if number == 0:
                    feedback_log.append(record)
                continue
            decisions.append({"strategy_id": name, **record})
            selected = record["selected_expert"] if kind == "hard" else None
            weights = [float(k == selected) for k in EXPERT_NAMES] if selected else None
            if kind == "soft":
                weights = (
                    record["soft_expert_weights"]
                    if record["final_soft_prediction"] is not None
                    else None
                )
            rows.append(
                _export(issuances[key], name, record[f"final_{kind}_prediction"], selected, weights)
            )
        runtime.append({"strategy_id": name, "seconds": perf_counter() - timer})
    result = pd.DataFrame(rows).sort_values(
        [ISSUE, "forecast_id", "strategy_id"], ignore_index=True
    )
    return {
        "forecasts": result,
        "decisions": pd.DataFrame(decisions),
        "outcomes": pd.DataFrame(feedback_log),
        "runtime": pd.DataFrame(runtime),
        "scored_outcomes": released.loc[
            released["forecast_id"].isin([e.forecast_id for e in live])
        ],
        "inputs": predictions.loc[predictions[ISSUE] >= start],
        "static_spec": pd.DataFrame([{"best": best, "weights": static_weights.tolist()}]),
    }


def _export(event, strategy, prediction, selected, weights) -> dict:
    return {
        "forecast_id": event.forecast_id,
        ISSUE: event.at,
        "delivery_start": event.delivery_start,
        "delivery_end": event.delivery_end,
        "forecast_horizon_minutes": event.horizon_minutes,
        "strategy_id": strategy,
        "stream_id": event.stream_id,
        "predicted_price_eur_mwh": prediction,
        "observable_reference_price": event.reference,
        "prediction_uncertainty": None,
        "selected_expert": selected,
        "expert_weights": weights,
        "available_at": event.at,
        "model_version": event.model_version,
    }


def curve_at(forecasts: pd.DataFrame, at: datetime, strategy: str) -> pd.DataFrame:
    """Latest as-of issuance for each genuinely forecast, yet-undelivered product."""
    at = _boundary(at)
    available = to_utc(forecasts["available_at"])
    issued = to_utc(forecasts[ISSUE])
    delivery = to_utc(forecasts["delivery_start"])
    eligible = forecasts.loc[
        forecasts["strategy_id"].eq(strategy)
        & (available <= at)
        & (issued <= at)
        & (delivery > at)
        & forecasts["predicted_price_eur_mwh"].notna()
    ]
    return (
        eligible.sort_values([ISSUE, "forecast_id"])
        .drop_duplicates(["stream_id", "delivery_start", "delivery_end"], keep="last")
        .sort_values("delivery_start")
    )
