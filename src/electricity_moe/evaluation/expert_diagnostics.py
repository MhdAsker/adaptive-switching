"""Specialization diagnostics using outer-validation predictions and snapshots."""

from __future__ import annotations

import numpy as np
import pandas as pd

from electricity_moe.features.expert_inputs import CONTROL, GROUPS
from electricity_moe.models.base import BaseExpert


def feature_group(column: str) -> str:
    if column in CONTROL:
        return "controls"
    return next(group for group, cols in GROUPS.items() if column in cols)


def shap_tables(model: BaseExpert, X: pd.DataFrame, ids: pd.Series, limit: int):
    if not limit or X.empty:
        return pd.DataFrame(), pd.DataFrame()
    indices = np.linspace(0, len(X) - 1, min(len(X), limit), dtype=int)
    sample = X.iloc[indices]
    forecast_ids = ids.loc[sample.index].to_numpy()
    features = list(model.features)
    contributions = model.explain(sample)
    records = pd.DataFrame(
        {
            "forecast_id": np.repeat(forecast_ids, len(features)),
            "expert": model.name,
            "feature": np.tile(features, len(sample)),
            "group": np.tile([feature_group(c) for c in features], len(sample)),
            "feature_value": sample[features].to_numpy().ravel(),
            "shap": contributions[:, :-1].ravel(),
            "base_value": np.repeat(contributions[:, -1], len(features)),
        }
    )
    # Cap quadratic TreeSHAP interaction work independently of the summary sample.
    interaction_sample = sample.iloc[: min(len(sample), 24)]
    values = model.explain(interaction_sample, interactions=True)
    left, right = np.triu_indices(len(features), 1)
    n = len(left)
    names = np.array(features)
    interactions = pd.DataFrame(
        {
            "forecast_id": np.repeat(forecast_ids[: len(values)], n),
            "expert": model.name,
            "feature_a": np.tile(names[left], len(values)),
            "feature_b": np.tile(names[right], len(values)),
            "shap_interaction": values[:, left, right].ravel(),
        }
    )
    return records, interactions


def grouped_permutation(
    model: BaseExpert,
    X: pd.DataFrame,
    y: pd.Series,
    block_rows: int,
    seed: int,
) -> list[dict]:
    # Rotate contiguous equal-size blocks together for each feature family.
    blocks = len(X) // block_rows
    if blocks < 2:
        return []
    rng = np.random.default_rng(seed)
    baseline = float(np.abs(model.predict(X) - y).mean())
    prefix = np.arange(blocks * block_rows).reshape(blocks, block_rows)
    groups = sorted({feature_group(name) for name in model.features})
    rows = []
    for group in groups:
        cols = [c for c in model.features if feature_group(c) == group]
        for repeat in range(5):
            rolled = np.roll(prefix, int(rng.integers(1, blocks)), axis=0).ravel()
            permuted = X.copy()
            permuted.loc[X.index[: len(rolled)], cols] = X.iloc[rolled][cols].to_numpy()
            mae = float(np.abs(model.predict(permuted) - y).mean())
            rows.append(
                {
                    "expert": model.name,
                    "group": group,
                    "repeat": repeat,
                    "mae_increase": mae - baseline,
                    "n_permuted": len(rolled),
                }
            )
    return rows
