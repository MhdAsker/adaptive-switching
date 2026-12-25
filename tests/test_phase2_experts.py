"""Synthetic software tests only. These values carry no empirical meaning."""

import numpy as np
import pandas as pd
import pytest

from electricity_moe.backtesting.phase2 import Phase2Config, run_validation
from electricity_moe.data.errors import DataContractError, FutureInformationError
from electricity_moe.data.forecast_feedback import read_released_outcomes
from electricity_moe.evaluation.expert_metrics import EXPERT_PREDICTIONS, oracle
from electricity_moe.features.expert_inputs import (
    CONTROL,
    DA_PRICE,
    FULL,
    ID_PRICE,
    ISSUE,
    build_expert_features,
)
from electricity_moe.models.base import OBJECTIVES
from electricity_moe.models.sample_weighting import RegimeRelevance, sample_weights
from electricity_moe.models.training import EXPERTS, TrainingConfig


@pytest.fixture(scope="module")
def snapshots():
    issue = pd.date_range("2025-01-01", periods=5 * 96, freq="15min", tz="UTC")
    i = np.arange(len(issue))
    delivery = issue + pd.Timedelta(hours=1)
    frame = pd.DataFrame(
        {
            ISSUE: issue,
            "delivery_start": delivery,
            "delivery_end": delivery + pd.Timedelta(minutes=15),
            "target_observed_at": issue + pd.Timedelta(minutes=35),
            "target_price_eur_mwh": 20 * np.sin(i / 11) - 5,
            "data_kind": "synthetic_test",
            "bidding_zone": "DE_LU",
        }
    )
    for key, values in {
        ID_PRICE: 19 * np.sin((i - 1) / 11) - 7,
        DA_PRICE: 12 * np.cos(i / 23),
        "wind_forecast_mw": 12000 + 1000 * np.sin(i / 12),
        "solar_forecast_mw": np.maximum(0, 10000 * np.sin(i * 2 * np.pi / 96)),
        "load_forecast_mw": 50000 + 5000 * np.cos(i / 15),
    }.items():
        frame[key] = values
        frame[f"{key}_available_at"] = issue - pd.Timedelta(seconds=30)
    frame["observable_price_event_time"] = issue - pd.Timedelta(minutes=1)
    frame.loc[2, ID_PRICE] = np.nan
    frame.loc[220, "target_price_eur_mwh"] = np.nan
    return frame


def test_price_and_feature_availability(snapshots):
    features = build_expert_features(snapshots)
    assert tuple(features) == FULL
    assert features[ID_PRICE].min() < 0
    assert np.isnan(features.loc[3, "id_lag_15m"])
    assert np.isfinite(features["solar_elevation_deg"]).all()
    assert features["supply_margin_mw"].isna().all()
    altered = snapshots.copy()
    altered.loc[5, "wind_forecast_mw_available_at"] = altered.loc[5, ISSUE] + pd.Timedelta(
        seconds=1
    )
    with pytest.raises(FutureInformationError, match="wind_forecast"):
        build_expert_features(altered)
    altered.loc[5, "wind_forecast_mw_available_at"] = pd.NaT
    with pytest.raises(DataContractError, match="own availability"):
        build_expert_features(altered)


def test_weights_training_only_and_bounded(snapshots):
    X = build_expert_features(snapshots)
    transform = RegimeRelevance().fit(X.iloc[:200])
    before = dict(transform.bounds)
    scores = transform.transform(X.iloc[200:].assign(wind_penetration=100))
    assert transform.bounds == before
    assert scores.stack().between(0, 1).all()
    weights = sample_weights(scores["wind"], 3)
    assert weights.mean() == pytest.approx(1)
    assert (weights > 0).all()
    assert sample_weights(scores["wind"], 0).eq(1).all()
    assert set(RegimeRelevance("rule").fit(X).transform(X)) == set(EXPERTS)


@pytest.mark.parametrize("name", list(EXPERTS))
def test_model_interface_and_serialization(tmp_path, snapshots, name):
    X = build_expert_features(snapshots).iloc[:100]
    y = snapshots.loc[X.index, "target_price_eur_mwh"]
    cls = EXPERTS[name]
    model = cls(params={"n_estimators": 3}, seed=8).fit(X, y)
    assert set(CONTROL) <= set(model.features)
    if name == "wind":
        assert "solar_forecast_mw" not in model.features
    expected = model.predict(X)
    np.testing.assert_array_equal(
        expected, cls(params={"n_estimators": 3}, seed=8).fit(X, y).predict(X)
    )
    np.testing.assert_allclose(model.explain(X.iloc[:3]).sum(axis=1), expected[:3], atol=1e-5)
    model.save(tmp_path)
    loaded = cls.load(tmp_path)
    np.testing.assert_array_equal(expected, loaded.predict(X))
    with pytest.raises(DataContractError, match="feature schema"):
        loaded.predict(X.drop(columns=model.features[0]))


def test_nested_validation_and_exports(snapshots):
    boundary = pd.Timestamp("2025-01-05", tz="UTC")
    config = Phase2Config(
        initial_train_days=2,
        inner_validation_days=1,
        validation_days=1,
        purge_minutes=0,
        training=TrainingConfig(
            tuning_trials=1,
            max_estimators=3,
            early_stopping_rounds=2,
            bootstrap_draws=10,
            explain_rows=2,
            permutation_block_rows=24,
            min_train_labels=8,
        ),
    )
    args = {"config": config, "test_start": boundary, "data_version": "synthetic-unit-test"}
    tables = run_validation(snapshots, **args)
    prediction = tables["validation_predictions"]
    joined = tables["validation_joined"]
    assert prediction["fold"].nunique() == 2
    assert prediction["best_static_expert"].nunique() == 1
    assert prediction["forecast_id"].is_unique and prediction[ISSUE].is_monotonic_increasing
    assert prediction[ISSUE].max() < boundary
    assert joined["target_observed_at"].max() < boundary
    assert prediction["forecast_horizon_minutes"].eq(60).all()
    assert not {"actual_price", "target_observed_at", "oracle_prediction"} & set(prediction)
    assert joined["actual_price"].isna().any()
    np.testing.assert_allclose(
        prediction["equal_weight_prediction"], prediction[list(EXPERT_PREDICTIONS)].mean(axis=1)
    )
    base = snapshots.set_index(ISSUE)[DA_PRICE]
    np.testing.assert_allclose(prediction["day_ahead_prediction"], base.loc[prediction[ISSUE]])
    assert not tables["ablations"].empty
    assert not tables["shap_interactions"].empty
    assert not tables["permutation"].empty
    assert tables["oracle_gap"]["mae_improvement"].iloc[0] >= 0
    adversarial = snapshots.copy()
    adversarial.loc[adversarial[ISSUE] >= boundary, "target_price_eur_mwh"] = 1e9
    pd.testing.assert_frame_equal(
        prediction, run_validation(adversarial, **args)["validation_predictions"]
    )


def test_oracle_and_native_objectives():
    data = pd.DataFrame({p: [i - 2] for i, p in enumerate(EXPERT_PREDICTIONS)})
    data["actual_price"] = -2
    assert oracle(data)["oracle_expert"].iat[0] == "wind"
    assert set(OBJECTIVES) == {"reg:absoluteerror", "reg:pseudohubererror", "reg:squarederror"}


def test_feedback_reads_only_released_rows(tmp_path):
    observed = pd.date_range("2025-01-01", periods=3, freq="15min", tz="UTC")
    path = tmp_path / "synthetic_outcomes.parquet"
    pd.DataFrame(
        {
            "forecast_id": ["a", "b", "c"],
            "target_observed_at": observed,
            "actual_price": [-10.0, 0.0, 999.0],
        }
    ).to_parquet(path, index=False)
    assert read_released_outcomes(path, observed[1])["forecast_id"].tolist() == ["a", "b"]
    assert read_released_outcomes(path, observed[1], after=observed[0])[
        "actual_price"
    ].tolist() == [0.0]
