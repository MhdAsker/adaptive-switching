"""Leakage-safe feature calculations for future expert groups."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from electricity_moe.data.errors import DataContractError
from electricity_moe.data.time import assert_available, to_utc


def _validate_feature_input(frame: pd.DataFrame, required: Iterable[str]) -> pd.DataFrame:
    missing = set(required) - set(frame.columns)
    if missing:
        raise DataContractError(f"missing feature inputs: {sorted(missing)}")
    result = frame.copy()
    result["forecast_issued_at"] = to_utc(result["forecast_issued_at"])
    result["available_at"] = to_utc(result["available_at"])
    assert_available(result)
    return result.sort_values("forecast_issued_at")


def build_fundamental_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Wind, solar, demand/scarcity, and interpretable interaction features."""
    required = {
        "forecast_issued_at",
        "available_at",
        "load_forecast_mw",
        "wind_forecast_mw",
        "solar_forecast_mw",
    }
    result = _validate_feature_input(frame, required)
    result["residual_load_mw"] = (
        result["load_forecast_mw"]
        - result["wind_forecast_mw"]
        - result["solar_forecast_mw"]
    )
    denominator = result["load_forecast_mw"].replace(0, np.nan)
    result["wind_penetration"] = result["wind_forecast_mw"] / denominator
    result["solar_penetration"] = result["solar_forecast_mw"] / denominator
    result["renewable_penetration"] = (
        result["wind_forecast_mw"] + result["solar_forecast_mw"]
    ) / denominator
    for column in ("wind_forecast_mw", "solar_forecast_mw", "residual_load_mw"):
        result[f"{column.removesuffix('_mw')}_ramp_mw"] = result[column].diff()
    result["wind_x_load_mw2"] = result["wind_forecast_mw"] * result["load_forecast_mw"]
    result["solar_x_load_mw2"] = result["solar_forecast_mw"] * result["load_forecast_mw"]
    if "conventional_available_mw" in result:
        result["supply_margin_mw"] = (
            result["conventional_available_mw"] - result["residual_load_mw"]
        )
        result["residual_x_conventional_mw2"] = (
            result["residual_load_mw"] * result["conventional_available_mw"]
        )
    return result


def build_market_features(
    frame: pd.DataFrame,
    *,
    price_column: str = "observable_price_eur_mwh",
    windows: tuple[int, ...] = (4, 12, 24),
) -> pd.DataFrame:
    """Build backward-looking price features after enforcing availability."""
    result = _validate_feature_input(
        frame, {"forecast_issued_at", "available_at", price_column}
    )
    result["price_return"] = result[price_column].diff()
    for window in windows:
        if window < 2:
            raise DataContractError("rolling windows must contain at least two observations")
        prior = result[price_column].shift(1)
        result[f"price_mean_{window}"] = prior.rolling(window, min_periods=2).mean()
        result[f"price_volatility_{window}"] = prior.rolling(window, min_periods=2).std()
    if "day_ahead_price_eur_mwh" in result:
        result["observable_id_da_spread_eur_mwh"] = (
            result[price_column] - result["day_ahead_price_eur_mwh"]
        )
    return result


def deterministic_daylight_indicator(
    delivery_start: pd.Series, *, sunrise_hour: int = 6, sunset_hour: int = 18
) -> pd.Series:
    """A deterministic calendar proxy; not a substitute for irradiance forecasts."""
    local = to_utc(delivery_start).dt.tz_convert("Europe/Berlin")
    return ((local.dt.hour >= sunrise_hour) & (local.dt.hour < sunset_hour)).astype("int8")

