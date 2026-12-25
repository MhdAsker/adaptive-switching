from __future__ import annotations

import math

import pandas as pd

from electricity_moe.data.transform import (
    build_id1_style_targets,
    normalize_energy_to_mwh,
    power_to_energy_mwh,
)


def test_unit_normalization() -> None:
    assert power_to_energy_mwh(pd.Series([4.0]), 15).iloc[0] == 1.0
    assert normalize_energy_to_mwh(pd.Series([2.0]), "GWh").iloc[0] == 2000.0


def test_target_contains_only_future_declared_window() -> None:
    products = pd.DataFrame(
        {
            "product_id": ["p1", "p2"],
            "delivery_start": pd.to_datetime(["2025-01-01T12:00Z", "2025-01-01T12:15Z"]),
            "delivery_end": pd.to_datetime(["2025-01-01T12:15Z", "2025-01-01T12:30Z"]),
        }
    )
    transactions = pd.DataFrame(
        {
            "product_id": ["p1", "p1", "p1"],
            "execution_time": pd.to_datetime(
                ["2025-01-01T10:59Z", "2025-01-01T11:00Z", "2025-01-01T11:29Z"]
            ),
            "price_eur_mwh": [999.0, 10.0, 20.0],
            "volume_mwh": [1.0, 1.0, 3.0],
        }
    )
    result = build_id1_style_targets(products, transactions)
    first = result.set_index("product_id").loc["p1"]
    second = result.set_index("product_id").loc["p2"]
    assert first["target_price_eur_mwh"] == 17.5
    assert first["target_observed_at"] == pd.Timestamp("2025-01-01T11:30Z")
    assert second["no_trade"]
    assert math.isnan(second["target_price_eur_mwh"])
