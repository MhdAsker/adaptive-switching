from __future__ import annotations

import pandas as pd
import pytest

from electricity_moe.data.contracts import ColumnRule, FrameContract
from electricity_moe.data.errors import DataContractError
from electricity_moe.data.validation import drop_exact_duplicates, validate_frame


def test_schema_missing_column_rejected() -> None:
    contract = FrameContract(
        name="prices",
        columns=[ColumnRule(name="price", nullable=False), ColumnRule(name="event_time")],
    )
    with pytest.raises(DataContractError, match="missing columns"):
        validate_frame(pd.DataFrame({"price": [1.0]}), contract)


def test_duplicate_identity_rejected() -> None:
    frame = pd.DataFrame({"id": [1, 1], "value": [2.0, 3.0]})
    contract = FrameContract(
        name="test", columns=[ColumnRule(name="id"), ColumnRule(name="value")], unique_by=["id"]
    )
    with pytest.raises(DataContractError, match="duplicate"):
        validate_frame(frame, contract)


def test_exact_duplicates_are_reported_and_removed_from_copy() -> None:
    original = pd.DataFrame({"x": [1, 1, 2]})
    clean, count = drop_exact_duplicates(original)
    assert count == 1
    assert clean["x"].tolist() == [1, 2]
    assert len(original) == 3


def test_required_missing_value_rejected() -> None:
    contract = FrameContract(name="x", columns=[ColumnRule(name="value", nullable=False)])
    with pytest.raises(DataContractError, match="nulls prohibited"):
        validate_frame(pd.DataFrame({"value": [1.0, None]}), contract)

