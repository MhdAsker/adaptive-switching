from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from electricity_moe.data.errors import LicensedDataRequiredError
from electricity_moe.data.ingestion import LicensedMarketDataSource, LocalTabularSource
from electricity_moe.visualization.eda import generate_real_intraday_eda


def test_licensed_source_requires_configuration() -> None:
    with pytest.raises(LicensedDataRequiredError):
        LicensedMarketDataSource(None)


def test_csv_ingestion(tmp_path: Path) -> None:
    path = tmp_path / "input.csv"
    pd.DataFrame({"a": [1], "b": [2]}).to_csv(path, index=False)
    frame, provenance = LocalTabularSource(path, required_columns=("a",)).fetch()
    assert frame.loc[0, "a"] == 1
    assert provenance is None


def test_synthetic_eda_is_refused(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "target_price_eur_mwh": [1.0],
            "delivery_start": ["2025-01-01T00:00Z"],
            "data_kind": ["synthetic_test"],
            "source_name": ["unit_test"],
        }
    )
    with pytest.raises(LicensedDataRequiredError):
        generate_real_intraday_eda(frame, tmp_path)

