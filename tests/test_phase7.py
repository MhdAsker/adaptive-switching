import numpy as np
import pandas as pd
import pytest

from electricity_moe.backtesting.idaep import LABEL, RELEASE
from electricity_moe.backtesting.phase7 import ReleasedHistory, adaptive_path, bias_path, fit_mask
from electricity_moe.data.errors import FutureInformationError
from electricity_moe.features.expert_inputs import DA_PRICE, ISSUE


def fixture():
    issued = pd.date_range("2025-01-01", periods=97, freq="h", tz="UTC")
    return pd.DataFrame(
        {ISSUE: issued, RELEASE: issued + pd.Timedelta(days=2), LABEL: 10.0, DA_PRICE: 8.0}
    )


def test_bias_and_expert_weights_wait_for_delayed_feedback():
    data = fixture()
    predictions = np.column_stack((np.zeros(len(data)), np.full(len(data), 10.0)))
    history = ReleasedHistory.build(data)
    bias = bias_path(history, predictions, data[LABEL].to_numpy(), np.zeros(len(data)), "mean", 7)
    assert np.all(bias[:48] == 0)
    np.testing.assert_equal(bias[48], [10, 0])
    _, weights = adaptive_path(history, predictions, data[LABEL].to_numpy(), 14)
    np.testing.assert_equal(weights[47], [0.5, 0.5])


def test_fit_mask_requires_mature_label_and_eligible_auction():
    data = fixture()
    data.loc[0, DA_PRICE] = np.nan
    boundary = pd.Timestamp("2025-01-03T02:00:00Z")
    selected = fit_mask(data, boundary, data[ISSUE].min(), 90, anchored=True)
    assert selected[selected].index.tolist() == [1]
    with pytest.raises(FutureInformationError, match="must follow"):
        ReleasedHistory.build(data.assign(**{RELEASE: data[ISSUE]}))


def test_future_target_adversary_cannot_change_existing_bias():
    data = fixture()
    estimates = np.zeros((len(data), 2))
    original = bias_path(
        ReleasedHistory.build(data),
        estimates,
        data[LABEL].to_numpy(),
        np.zeros(len(data)),
        "median",
        7,
    )
    corrupted = data.copy()
    corrupted.loc[24, LABEL] = 9999
    changed = bias_path(
        ReleasedHistory.build(corrupted),
        estimates,
        corrupted[LABEL].to_numpy(),
        np.zeros(len(data)),
        "median",
        7,
    )
    np.testing.assert_equal(original[:72], changed[:72])
