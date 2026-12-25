"""Synthetic verification of the online system and delayed-feedback protocol."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from electricity_moe.backtesting.phase3_experiment import (
    ExperimentConfig,
    ablation_results,
    evaluate_replay,
    select_validation_settings,
)
from electricity_moe.backtesting.walk_forward import curve_at, walk_forward
from electricity_moe.data.errors import DataContractError, FutureInformationError
from electricity_moe.evaluation.statistical_tests import block_intervals, diebold_mariano, holm
from electricity_moe.features.expert_inputs import ISSUE
from electricity_moe.models.sample_weighting import EXPERT_NAMES
from electricity_moe.online.drift_detection import CUSUM
from electricity_moe.online.engine import OnlineEngine, explain_decision
from electricity_moe.online.event_queue import ForecastEvent, OutcomeEvent
from electricity_moe.online.hard_selector import select_expert
from electricity_moe.online.soft_mixture import hedge_update, mixture_weights
from electricity_moe.online.state import OnlineConfig, Prior
from electricity_moe.regimes.gating import fundamental_gating

ZERO = datetime(2025, 1, 1, tzinfo=UTC)


def issue(key, minutes, predictions=(0.0, 10.0, 20.0, 30.0, 40.0), relevance=(0.0,) * 5):
    at = ZERO + timedelta(minutes=minutes)
    return ForecastEvent(
        forecast_id=key,
        at=at,
        delivery_start=at + timedelta(hours=1),
        delivery_end=at + timedelta(minutes=75),
        model_version="synthetic-test",
        predictions=predictions,
        relevance=relevance,
        reference=5.0,
    )


def label(key, minutes, actual):
    return OutcomeEvent(forecast_id=key, at=ZERO + timedelta(minutes=minutes), actual=actual)


def decisions(engine, events):
    return [e for e in engine.replay(events) if e["kind"] == "decision"]


def test_delayed_out_of_order_tie_and_multiple_pending():
    engine = OnlineEngine(OnlineConfig(fundamental=0, prior_strength=0, holding_minutes=0))
    result = decisions(
        engine,
        [
            issue("two", 15),
            label("two", 60, 10),
            issue("one", 0),
            issue("three", 60),
            issue("four", 45),
            label("one", 90, 0),
            issue("five", 89),
        ],
    )
    assert [r["forecast_id"] for r in result] == ["one", "two", "four", "three", "five"]
    assert result[2]["rolling_expert_errors"] == [None] * 5
    assert result[3]["selected_expert"] == "solar"
    assert result[3]["rolling_expert_errors"][:2] == [10, 0]
    assert result[4]["rolling_expert_errors"][:2] == [10, 0]
    assert engine.state.resolved == {"one", "two"}
    assert set(engine.state.pending) == {"three", "four", "five"}


def test_future_access_and_duplicates_rejected_without_state_change():
    engine = OnlineEngine(OnlineConfig())
    first = issue("a", 0)
    with pytest.raises(FutureInformationError):
        engine.advance(first.at, [label("a", 30, 2)])
    assert engine.state.clock is None
    with pytest.raises(DataContractError, match="previously issued"):
        list(engine.replay([label("a", 0, 0), first]))
    list(engine.replay([first, label("a", 30, 0)]))
    with pytest.raises(DataContractError, match="duplicate"):
        list(engine.replay([label("a", 31, 9)]))
    assert engine.state.tracker.histories[0].total == 1


def test_missing_forecast_and_untraded_label():
    engine = OnlineEngine(OnlineConfig())
    a = issue("a", 0, (None, 1, 2, None, None))
    b = issue("b", 30, (None,) * 5)
    results = decisions(engine, [a, b, label("a", 30, None), label("b", 60, -8)])
    assert results[0]["selected_expert"] == "solar"
    np.testing.assert_allclose(results[0]["soft_expert_weights"], [0, 0.5, 0.5, 0, 0])
    assert results[1]["final_soft_prediction"] is None
    assert results[1]["final_hard_prediction"] is None
    assert engine.state.resolved == {"a", "b"}
    assert all(x.total == 0 for x in engine.state.tracker.histories)


def test_rolling_and_ewma_by_count_and_time():
    a, b = issue("a", 0), issue("b", 30)
    tracker = OnlineEngine(OnlineConfig(ewma_alpha=0.25)).state.tracker
    tracker.update([(a, label("a", 30, 2))], alpha=0.25, tau_hours=None, max_count=100)
    tracker.update([(b, label("b", 90, -6))], alpha=0.25, tau_hours=None, max_count=100)
    state = tracker.snapshot(label("b", 90, -6).at, None, None)[0]
    assert (state["mae"], state["signed_error"], state["ewma"]) == (4, -2, 3)
    assert state["rmse"] == pytest.approx(np.sqrt(20))
    assert tracker.snapshot(label("b", 90, -6).at, 0.5, None)[0]["count"] == 1
    assert tracker.snapshot(label("b", 90, -6).at, None, 1)[0]["mae"] == 6
    decay = OnlineEngine(OnlineConfig()).state.tracker
    for pair in [(a, label("a", 30, 2)), (b, label("b", 90, -6))]:
        decay.update([pair], alpha=0.25, tau_hours=1, max_count=100)
    assert decay.histories[0].ewma == pytest.approx(2 + 4 * (1 - np.exp(-1)))


def test_prior_and_relevance_change_selection():
    cutoff = issue("target", 120).at
    prior = Prior.fit(
        [
            (issue("prior", 0), label("prior", 30, 20)),
            (issue("future", 100), label("future", 140, -10000)),
        ],
        cutoff,
    )
    with pytest.raises(FutureInformationError):
        list(OnlineEngine(OnlineConfig(), prior).replay([issue("early", 0)]))
    performance = decisions(
        OnlineEngine(OnlineConfig(prior="best", fundamental=0), prior), [issue("a", 120)]
    )[0]
    assert performance["selected_expert"] == "scarcity"
    relevance = decisions(
        OnlineEngine(OnlineConfig(performance=0)),
        [
            issue("b", 0, relevance=(0, 1, 0, 0, 0)),
            issue("c", 30, relevance=(1, 0, 0, 0, 0)),
        ],
    )
    assert [r["selected_expert"] for r in relevance] == ["solar", "wind"]
    assert "+2.000" in explain_decision(relevance[1])
    np.testing.assert_allclose(fundamental_gating((None,) * 5, 0.1), [0.2] * 5)


def test_switch_penalty_hysteresis_minimum_hold_and_missing():
    score = np.array([-0.05, 0.0])
    ok = np.array([True, True])
    assert (
        select_expert(score, ok, 0, penalty=0.06, hysteresis=0, min_hold_met=True, drift=False)[0]
        == 0
    )
    assert (
        select_expert(score, ok, 0, penalty=0, hysteresis=0.05, min_hold_met=True, drift=False)[1]
        == "hysteresis"
    )
    assert (
        select_expert(score, ok, 0, penalty=0, hysteresis=0, min_hold_met=False, drift=False)[0]
        == 0
    )
    assert (
        select_expert(score, ok, 0, penalty=0, hysteresis=0, min_hold_met=False, drift=True)[0] == 1
    )
    assert (
        select_expert(
            score,
            ~np.array([True, False]),
            0,
            penalty=99,
            hysteresis=99,
            min_hold_met=False,
            drift=False,
        )[1]
        == "missing_incumbent"
    )


def test_soft_normalization_fixed_share_and_regime_recovery():
    w = mixture_weights(
        np.array([2.0, 4.0, 1.0]),
        np.array([True, False, True]),
        np.array([0.0, 1.0, 0.0]),
        temperature=0.01,
        smoothing=0.4,
        floor=0.05,
    )
    np.testing.assert_allclose(w, [0.95, 0, 0.05])
    updated = hedge_update(np.array([0.99, 0.01]), np.array([1e6, 0]), 1, 0.9, 0.02)
    assert updated[1] > 0.01 and updated.sum() == pytest.approx(1)
    cfg = OnlineConfig(
        window_count=1,
        prior_strength=0,
        fundamental=0,
        hysteresis=0,
        penalty=0,
        holding_minutes=0,
        smoothing=1,
    )
    records = decisions(
        OnlineEngine(cfg),
        [issue("a", 0), label("a", 30, 0), issue("b", 30), label("b", 60, 10), issue("c", 60)],
    )
    assert records[1]["selected_expert"] == "wind"
    assert records[2]["selected_expert"] == "solar"
    assert records[2]["soft_expert_weights"][1] > records[1]["soft_expert_weights"][1]


def test_alert_and_checkpoint_restore(tmp_path):
    detector = CUSUM()
    options = {"threshold": 2, "slack": 0.1, "warmup": 2}
    assert not detector.update(0, ZERO, **options)
    assert not detector.update(0, ZERO, **options)
    assert detector.update(3, ZERO, **options)
    engine = OnlineEngine(OnlineConfig(drift_warmup=2, drift_threshold=0.5))
    decisions(engine, [issue("a", 0), issue("b", 10), label("a", 30, 0)])
    path = tmp_path / "engine.json"
    engine.save(path)
    restored = OnlineEngine.load(path)
    next_events = [label("b", 40, -80), issue("c", 40)]
    assert list(engine.replay(next_events)) == list(restored.replay(next_events))
    assert engine.state == restored.state


def test_dst_and_continuous_state():
    a = ForecastEvent(
        forecast_id="fall-a",
        at="2025-10-26T02:00:00+02:00",
        delivery_start="2025-10-26T02:00:00+01:00",
        delivery_end="2025-10-26T02:15:00+01:00",
        predictions=(1.0,) * 5,
        relevance=(0.0,) * 5,
        model_version="synthetic-test",
    )
    b = a.model_copy(
        update={
            "forecast_id": "fall-b",
            "at": a.at + timedelta(hours=1),
            "delivery_start": a.delivery_start + timedelta(hours=1),
            "delivery_end": a.delivery_end + timedelta(hours=1),
        }
    )
    feed = OutcomeEvent(forecast_id=a.forecast_id, at=a.at + timedelta(minutes=30), actual=0)
    rows = decisions(OnlineEngine(OnlineConfig()), [b, a, feed])
    assert (rows[1][ISSUE] - rows[0][ISSUE]).total_seconds() == 3600
    assert rows[1]["rolling_expert_errors"] == [1.0] * 5
    next_day = issue("next", 24 * 60)
    before = issue("before", 0)
    events = [before, label("before", 30, 0), next_day]
    assert decisions(OnlineEngine(OnlineConfig()), events)[1]["performance_state"][0]["total"] == 1
    assert (
        decisions(OnlineEngine(OnlineConfig(daily_reset=True)), events)[1]["performance_state"][0][
            "total"
        ]
        == 0
    )


@pytest.fixture
def phase3_frames():
    issued, observed = [], []
    for i in range(18):
        e = issue(str(i), i * 15, relevance=(0.8, 0.2, 0.4, 0.6, 0.3))
        y = label(str(i), i * 15 + 35, -2.0 if i < 9 else 9.0)
        issued.append(
            {
                "forecast_id": e.forecast_id,
                ISSUE: e.at,
                "delivery_start": e.delivery_start,
                "delivery_end": e.delivery_end,
                "model_version": e.model_version,
                "model_fitted_at": ZERO,
                "persistence_prediction": 6.0,
                "day_ahead_prediction": 5.0,
                "linear_prediction": 3.0,
                "full_xgboost_prediction": 2.0,
                **{f"{k}_prediction": p for k, p in zip(EXPERT_NAMES, e.predictions, strict=True)},
                **{f"{k}_relevance": r for k, r in zip(EXPERT_NAMES, e.relevance, strict=True)},
            }
        )
        observed.append(
            {
                "forecast_id": y.forecast_id,
                "target_observed_at": y.at,
                "actual_price": y.actual,
                "extreme_low": -1.0,
                "extreme_high": 8.0,
            }
        )
    return pd.DataFrame(issued), pd.DataFrame(observed)


def test_deterministic_replay_baselines_final_isolation_and_curve(phase3_frames):
    issued, outcomes = phase3_frames
    settings = {
        "start": ZERO + timedelta(minutes=90),
        "end": ZERO + timedelta(minutes=210),
        "config": OnlineConfig(),
    }
    first = walk_forward(issued, outcomes, **settings)
    later = outcomes.copy()
    later.loc[later["target_observed_at"] >= settings["end"], "actual_price"] = 1e9
    shuffled = issued.sample(frac=1, random_state=4)
    second = walk_forward(shuffled, later, **settings)
    pd.testing.assert_frame_equal(first["forecasts"], second["forecasts"])
    pd.testing.assert_frame_equal(first["decisions"], second["decisions"])
    assert set(first["forecasts"]["strategy_id"]) == {*(f"B{i:02}" for i in range(1, 16)), "hedge"}
    assert not {"target_observed_at", "actual_price"} & set(first["forecasts"])
    curve = curve_at(first["forecasts"], settings["start"], "B13")
    assert len(curve) == 1 and curve[ISSUE].max() == settings["start"]
    results = evaluate_replay(first, ExperimentConfig(bootstrap_draws=10))
    assert results["evaluation"]["strategy_id"].eq("oracle_prediction").any()
    assert results["behavior"]["slice"].eq("wind").any()
    damaged = issued.copy()
    damaged.loc[6, "model_fitted_at"] = damaged.loc[6, ISSUE] + pd.Timedelta(seconds=1)
    with pytest.raises(FutureInformationError, match="model fit"):
        walk_forward(damaged, outcomes, **settings)


def test_statistics_pauses_when_sample_is_thin_and_holm():
    daily = pd.DataFrame(
        {
            "n": [2] * 8,
            "abs_a": [1.0, 2] * 4,
            "abs_b": [4.0, 3] * 4,
            "sq_a": [1.0, 4] * 4,
            "sq_b": [16.0, 9] * 4,
        }
    )
    result = diebold_mariano(daily, lag=2)
    assert result["mae_diff"] == -1 and result["dm"] < 0
    assert block_intervals(daily, 2, 40, 4)["mae_high"] < 0
    assert np.isnan(block_intervals(daily, 7)["mae_low"])
    np.testing.assert_allclose(holm([0.03, 0.01, 0.5]), [0.06, 0.03, 0.5])


def test_development_selection_and_ablations(phase3_frames):
    issued, outcomes = phase3_frames
    settings = ExperimentConfig(sensitivity=False, minimum_validation_labels=3, bootstrap_draws=10)
    start, end = ZERO + timedelta(minutes=90), ZERO + timedelta(minutes=210)
    _, name, sensitivity = select_validation_settings(issued, outcomes, start, end, settings)
    assert name in {"default/hard", "default/soft"}
    assert sensitivity["paired_n"].unique().tolist() == [6]
    ablations = ablation_results(issued, outcomes, start, end, settings.online)
    assert "identical_full_feature_experts_soft" in ablations["strategy_id"].tolist()
    assert ablations.loc[ablations["strategy_id"] == "complete_soft", "mae_difference"].iat[0] == 0


def test_model_schedule_uses_only_mature_labels(monkeypatch, phase3_frames):
    import electricity_moe.backtesting.model_schedule as schedule

    issued, outcomes = phase3_frames
    input_rows = issued.merge(outcomes, on="forecast_id").rename(
        columns={"actual_price": "target_price_eur_mwh"}
    )
    input_rows["bidding_zone"] = "DE_LU"
    input_rows["data_kind"] = "synthetic_test"
    input_rows["observable_price_eur_mwh"] = input_rows["persistence_prediction"]
    input_rows["observable_price_eur_mwh_available_at"] = input_rows[ISSUE]
    input_rows["observable_price_event_time"] = input_rows[ISSUE]
    recipe = {
        "objective": "reg:absoluteerror",
        "params": {"n_estimators": 1},
        "rounds": 1,
        "alpha": 0.0,
        "mae": 1.0,
        "seconds": 0.01,
    }
    fit_edges = []

    class Estimator:
        def predict(self, X):
            return np.zeros(len(X))

    def fit_spy(name, choice, X, y, relevance, settings):
        fit_edges.append(int(X.index.max()))
        return Estimator()

    monkeypatch.setattr(schedule, "fit_choice", fit_spy)
    run = {
        "config": {"training": {"min_train_labels": 2}, "model_version": "synthetic-test"},
        "folds": [
            {
                "train_end": ZERO.isoformat(),
                "validation_end": (ZERO + timedelta(minutes=60)).isoformat(),
                "ridge": {"alpha": 1.0},
                "choices": {k: recipe for k in (*EXPERT_NAMES, "full_xgboost")},
            }
        ],
    }
    kwargs = {
        "cutoffs": [ZERO + timedelta(minutes=90), ZERO + timedelta(minutes=150)],
        "end": ZERO + timedelta(minutes=210),
        "recipe_cutoff": ZERO + timedelta(minutes=90),
        "data_version": "synthetic-test",
    }
    # Index 4's outcome arrives at minute 95, after the first fit. Index 8 arrives at 155.
    result, labels = schedule.scheduled_predictions(input_rows, run, **kwargs)
    assert fit_edges == [3] * 6 + [7] * 6
    assert result.groupby("model_fitted_at").size().tolist() == [4, 4]
    assert set(labels["forecast_id"]) <= set(result["forecast_id"])
    kwargs["recipe_cutoff"] = ZERO + timedelta(minutes=91)
    with pytest.raises(FutureInformationError, match="recipe selection"):
        schedule.scheduled_predictions(input_rows, run, **kwargs)


def test_reporting_and_export_path_without_synthetic_figures(monkeypatch, tmp_path, phase3_frames):
    from matplotlib.figure import Figure

    from scripts.run_phase3 import write_run

    issued, outcomes = phase3_frames
    settings = ExperimentConfig(bootstrap_draws=10)
    result = walk_forward(
        issued,
        outcomes,
        start=ZERO + timedelta(minutes=90),
        end=ZERO + timedelta(minutes=210),
        config=settings.online,
    )
    result.update(evaluate_replay(result, settings))
    filenames = []
    monkeypatch.setattr(Figure, "savefig", lambda self, path, **kwargs: filenames.append(path.name))
    location = tmp_path / "synthetic_reporting_test"
    write_run(location, result, {"data_kind": "synthetic_test"}, "test_run.json")
    saved = pd.read_parquet(location / "forecasts.parquet")
    assert "actual_price" not in saved and len(saved) == len(result["forecasts"])
    assert "regime_performance.png" in filenames
    assert list((location / "figures").iterdir()) == []
