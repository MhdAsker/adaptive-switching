from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def synthetic_fundamentals() -> pd.DataFrame:
    """Synthetic software fixture; never empirical evidence."""
    issue = pd.date_range("2025-01-01", periods=8, freq="15min", tz="UTC")
    return pd.DataFrame(
        {
            "forecast_issued_at": issue,
            "available_at": issue - pd.Timedelta(minutes=2),
            "load_forecast_mw": [50_000, 50_200, 50_400, 50_600, 50_500, 50_300, 50_100, 50_000],
            "wind_forecast_mw": [10_000, 10_100, 10_400, 10_800, 11_000, 10_900, 10_700, 10_600],
            "solar_forecast_mw": [0, 0, 50, 100, 150, 200, 250, 300],
        }
    )

