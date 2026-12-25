from __future__ import annotations

import pandas as pd
import pytest

from electricity_moe.data.asof import availability_asof_join
from electricity_moe.data.errors import FutureInformationError
from electricity_moe.features.builders import build_fundamental_features, build_market_features


def test_asof_join_uses_availability_not_event_time() -> None:
    issues = pd.DataFrame(
        {"forecast_issued_at": pd.to_datetime(["2025-01-01T10:00Z", "2025-01-01T10:10Z"])}
    )
    observations = pd.DataFrame(
        {
            "event_time": pd.to_datetime(["2025-01-01T09:00Z", "2025-01-01T09:30Z"]),
            "available_at": pd.to_datetime(["2025-01-01T09:05Z", "2025-01-01T10:05Z"]),
            "value": [1, 2],
        }
    )
    result = availability_asof_join(issues, observations)
    assert result["value"].tolist() == [1, 2]


def test_adversarial_future_fundamental_rejected(synthetic_fundamentals: pd.DataFrame) -> None:
    bad = synthetic_fundamentals.copy()
    bad.loc[3, "available_at"] = bad.loc[3, "forecast_issued_at"] + pd.Timedelta(seconds=1)
    with pytest.raises(FutureInformationError):
        build_fundamental_features(bad)


def test_residual_load_uses_forecasts(synthetic_fundamentals: pd.DataFrame) -> None:
    result = build_fundamental_features(synthetic_fundamentals)
    expected = (
        synthetic_fundamentals.loc[0, "load_forecast_mw"]
        - synthetic_fundamentals.loc[0, "wind_forecast_mw"]
        - synthetic_fundamentals.loc[0, "solar_forecast_mw"]
    )
    assert result.loc[0, "residual_load_mw"] == expected


def test_rolling_market_features_exclude_current_price() -> None:
    issue = pd.date_range("2025-01-01", periods=4, freq="15min", tz="UTC")
    frame = pd.DataFrame(
        {
            "forecast_issued_at": issue,
            "available_at": issue,
            "observable_price_eur_mwh": [1.0, 2.0, 100.0, 4.0],
        }
    )
    result = build_market_features(frame, windows=(2,))
    assert result.loc[2, "price_mean_2"] == 1.5

