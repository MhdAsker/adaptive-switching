"""Isolated synthetic market scenario using the repository's real research machinery."""

from functools import lru_cache

import numpy as np
import pandas as pd

from electricity_moe.backtesting.phase3_experiment import ExperimentConfig, evaluate_replay
from electricity_moe.backtesting.walk_forward import walk_forward
from electricity_moe.features.expert_inputs import (
    DA_PRICE,
    ID_PRICE,
    ISSUE,
    build_expert_features,
)
from electricity_moe.models.base import BaseExpert
from electricity_moe.models.sample_weighting import RegimeRelevance, sample_weights
from electricity_moe.models.training import EXPERTS
from electricity_moe.online.state import OnlineConfig
from electricity_moe.trading.battery import Battery
from electricity_moe.trading.constraints import Product
from electricity_moe.trading.execution import Execution
from electricity_moe.trading.experiment import Market, TradingConfig, compare_strategies
from electricity_moe.trading.optimizer import Policy

DEMO_SEED = 4287
DAY = 96
BATTERIES = {"1h": 1.0, "2h": 2.0, "4h": 4.0}


@lru_cache(maxsize=1)
def demo_forecasts():
    rng = np.random.default_rng(DEMO_SEED)
    train_end, shown = 10 * DAY, 11 * DAY
    n = shown + 3 * DAY
    idx = np.arange(n)
    issue = pd.date_range("2025-11-07T23:00:00Z", periods=n, freq="15min")
    delivery = issue + pd.Timedelta(hours=1)
    hour = (idx / 4 + 1) % 24
    daylight = np.maximum(0, np.sin((hour - 6) * np.pi / 12))
    midday = np.exp(-(((hour - 13) / 3.2) ** 2))
    morning = np.exp(-(((hour - 8) / 2.1) ** 2))
    evening = np.exp(-(((hour - 19) / 2.7) ** 2))
    wind = 19_500 + 7_000 * np.sin(idx / 21) + 3_900 * np.sin(idx / 8.5)
    solar = 29_000 * daylight**1.8 * (0.82 + 0.18 * np.sin(idx / 36))
    load = 49_000 + 8_000 * morning + 12_000 * evening + 900 * np.sin(idx / 15)
    capacity = 40_000 + 5_000 * np.sin(idx / 19)
    load_gap = load - wind - solar
    da = 67 + 29 * morning + 39 * evening - 33 * midday
    scale = 2 + 5 * np.maximum(0, np.sin(idx / 17))
    pulse = np.sin(idx / 6) * (5 + 13 * np.maximum(0, np.sin(idx / 15)))
    price = (
        da
        + 0.0032 * (19_500 - wind)
        + 0.0026 * (load_gap - 27_000)
        - 31 * midday
        + 0.002 * np.maximum(0, load_gap - capacity)
        + pulse
        + rng.normal(0, scale)
    )
    # A fixture rule change shifts errors in the replay period.
    price += np.where(idx >= shown + 140, 11 * np.sin(idx / 5.2) + 6, 0)
    market = np.r_[np.full(3, np.nan), price[:-3]]
    inputs = {
        ID_PRICE: market,
        DA_PRICE: da,
        "wind_forecast_mw": wind,
        "wind_onshore_forecast_mw": wind * 0.73,
        "wind_offshore_forecast_mw": wind * 0.27,
        "wind_prev_delivery_mw": np.r_[wind[0], wind[:-1]],
        "wind_forecast_revision_mw": 1350 * np.sin(idx / 8),
        "wind_speed_ms": 6 + wind / 5000,
        "solar_forecast_mw": solar,
        "solar_prev_delivery_mw": np.r_[solar[0], solar[:-1]],
        "solar_forecast_revision_mw": 1000 * midday * np.cos(idx / 11),
        "shortwave_radiation_wm2": daylight * 530,
        "cloud_cover_pct": 45 + 32 * np.cos(idx / 22),
        "load_forecast_mw": load,
        "load_prev_delivery_mw": np.r_[load[0], load[:-1]],
        "conventional_available_mw": capacity,
        "import_available_mw": 7800 + 500 * np.sin(idx / 29),
        "trading_volume_mwh": 31 + scale * 4,
        "transaction_count": 8 + scale * 4,
    }
    data = pd.DataFrame(inputs).assign(
        forecast_issued_at=issue,
        delivery_start=delivery,
        observable_price_event_time=issue - pd.Timedelta(minutes=1),
    )
    for key in inputs:
        data[f"{key}_available_at"] = issue
    features = build_expert_features(data)
    train = features.iloc[:train_end]
    later = features.iloc[train_end:]
    regimes = RegimeRelevance().fit(train)
    weights = regimes.transform(train)
    relevance = regimes.transform(later)
    prior = issue[train_end:]
    predictions = pd.DataFrame(
        {
            ISSUE: prior,
            "delivery_start": delivery[train_end:],
            "delivery_end": delivery[train_end:] + pd.Timedelta(minutes=15),
            "model_fitted_at": issue[train_end],
            "model_version": "illustrative-xgb-1",
            "forecast_id": [f"demo-{i}" for i in idx[train_end:]],
            "persistence_prediction": market[train_end:],
            "day_ahead_prediction": da[train_end:],
        },
        index=later.index,
    )
    label = pd.Series(price[:train_end], index=train.index)
    # Keep the last three unreleased training labels out of the fit.
    fit = train.iloc[:-3]
    params = {"n_estimators": 86, "max_depth": 4, "learning_rate": 0.09, "min_child_weight": 4}
    for name, expert_cls in EXPERTS.items():
        expert = expert_cls(params=params, seed=DEMO_SEED).fit(
            fit,
            label.iloc[:-3],
            sample_weights(weights[name].iloc[:-3], 1.5),
        )
        predictions[f"{name}_prediction"] = expert.predict(later)
        predictions[f"{name}_relevance"] = relevance[name]
    pooled = BaseExpert(params=params, seed=DEMO_SEED).fit(fit, label.iloc[:-3])
    predictions["full_xgboost_prediction"] = pooled.predict(later)
    for name in (
        "wind_forecast_mw",
        "solar_forecast_mw",
        "load_forecast_mw",
        "residual_load_mw",
        "price_volatility",
        "wind_penetration",
        "solar_penetration",
        "supply_margin_mw",
        "price_change_60m",
    ):
        predictions[name] = later[name]
    focus = predictions["residual_load_mw"]
    predictions["high_residual_load"] = focus > train["residual_load_mw"].quantile(0.8)
    outcomes = pd.DataFrame(
        {
            "forecast_id": predictions["forecast_id"],
            "actual_price": price[train_end:],
            "target_observed_at": prior + pd.Timedelta(minutes=35),
            "extreme_low": label.quantile(0.05),
            "extreme_high": label.quantile(0.95),
        }
    )
    online = OnlineConfig(
        window_count=14,
        window_hours=6,
        prior_strength=3,
        drift_warmup=8,
        drift_threshold=1.6,
        drift_slack=0.14,
        hysteresis=0.035,
        penalty=0.025,
        smoothing=0.58,
    )
    start = issue[shown]
    bundle = walk_forward(
        predictions, outcomes, start=start, end=issue[-1] + pd.Timedelta(hours=2), config=online
    )
    report = evaluate_replay(bundle, ExperimentConfig(bootstrap_draws=25, online=online))
    return bundle, report, outcomes, start


@lru_cache(maxsize=3)
def demo_trading(preset: str):
    bundle, report, outcomes, start = demo_forecasts()
    issued = bundle["inputs"]
    products = [
        Product(
            start=r.delivery_start,
            end=r.delivery_end,
            opens=r.delivery_start - pd.Timedelta(hours=6),
            gate=r.delivery_start - pd.Timedelta(minutes=30),
        )
        for r in issued.itertuples()
    ]
    table = issued[["forecast_id", "delivery_start"]].merge(outcomes, on="forecast_id")
    settlement = dict(zip(table["delivery_start"], table["actual_price"], strict=True))
    forecasts = bundle["forecasts"]
    reference = issued[[ISSUE, "forecast_id", "day_ahead_prediction"]].copy()
    reference = reference.rename(columns={"day_ahead_prediction": "predicted_price_eur_mwh"})
    # The fixture publishes one synthetic day-ahead curve before replay begins.
    reference[ISSUE] = start - pd.Timedelta(hours=2)
    reference["available_at"] = reference[ISSUE]
    reference["delivery_start"] = issued["delivery_start"]
    reference["strategy_id"] = "DA_REFERENCE"
    forecasts = pd.concat([forecasts, reference], ignore_index=True)
    battery = Battery(capacity_mwh=BATTERIES[preset])
    config = TradingConfig(
        battery=battery,
        execution=Execution(mode="index_proxy", latency_seconds=6),
        policy=Policy(horizon_hours=4, use_day_ahead_reference=True),
    )
    simulation = compare_strategies(
        Market(products, [], settlement),
        forecasts,
        config,
        start,
        drift="B14",
        alternate_drift="B15",
        scored=report["scored"],
        bound=True,
    )
    return simulation, config
