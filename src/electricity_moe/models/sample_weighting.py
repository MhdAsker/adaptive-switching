"""Fit interpretable relevance transformations on training features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from electricity_moe.data.errors import DataContractError

# direction, physical rule threshold, and scale. Thresholds are prospective heuristics.
COMPONENTS = {
    "wind": {
        "wind_penetration": (1, 0.30, 0.30),
        "wind_ramp_mw": (0, 1000, 2000),
        "wind_forecast_revision_mw": (0, 1000, 2000),
        "wind_forecast_uncertainty_mw": (1, 1500, 2000),
    },
    "solar": {
        "solar_penetration": (1, 0.20, 0.25),
        "solar_ramp_mw": (0, 1000, 2000),
        "solar_forecast_revision_mw": (0, 1000, 2000),
        "solar_elevation_deg": (1, 15, 25),
    },
    "scarcity": {
        "load_forecast_mw": (1, 65000, 20000),
        "residual_load_mw": (1, 45000, 20000),
        "residual_load_ramp_mw": (1, 1000, 3000),
        "supply_margin_mw": (-1, -8000, 15000),
    },
    "momentum": {
        "price_volatility": (1, 15, 35),
        "price_change_60m": (0, 20, 40),
        "transaction_count": (1, 10, 30),
        "trading_volume_mwh": (1, 20, 60),
    },
}
EXPERT_NAMES = (*COMPONENTS, "interaction")
STRENGTHS = (0.0, 0.5, 1.5, 3.0)


def _oriented(x: pd.Series, direction: int) -> pd.Series:
    return x.abs() if direction == 0 else x * direction


class RegimeRelevance:
    def __init__(self, method: str = "quantile", *, components=None) -> None:
        if method not in {"quantile", "rule", "ramp"}:
            raise DataContractError("regime method must be quantile, rule, or ramp")
        self.method = method
        self.components = COMPONENTS if components is None else components
        self.bounds: dict[str, tuple[float, float]] | None = None

    def fit(self, X: pd.DataFrame) -> RegimeRelevance:
        self.bounds = {}
        for group in self.components.values():
            for name, (direction, threshold, scale) in group.items():
                values = _oriented(X[name], direction).dropna()
                if values.empty:
                    continue
                q = values.quantile([0.50, 0.90])
                lo, hi = float(q.iloc[0]), float(q.iloc[1])
                if self.method in {"rule", "ramp"}:
                    lo, hi = threshold, threshold + scale
                if hi > lo and values.nunique() > 1:
                    self.bounds[name] = (lo, hi)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.bounds is None:
            raise DataContractError("fit relevance on training rows first")
        scores = {}
        for expert, components in self.components.items():
            signals = {}
            for name, (direction, _, _) in components.items():
                if name in self.bounds:
                    lo, hi = self.bounds[name]
                    x = _oriented(X[name], direction)
                    signals[name] = (
                        (x >= lo).astype(float).where(x.notna())
                        if self.method == "rule"
                        else ((x - lo) / (hi - lo)).clip(0, 1)
                    )
            scores[expert] = pd.DataFrame(signals, index=X.index).mean(axis=1)
        result = pd.DataFrame(scores, index=X.index)
        fundamentals = result[["wind", "solar", "scarcity"]]
        # Two meaningful fundamental signals of similar size imply a mixed state.
        ordered = np.sort(fundamentals.fillna(-1).to_numpy(), axis=1)
        mixed = ordered[:, -2] * (1 - (ordered[:, -1] - ordered[:, -2]))
        result["interaction"] = np.where(ordered[:, -2] >= 0, mixed, np.nan)
        return result


def sample_weights(relevance: pd.Series, alpha: float) -> pd.Series:
    if not np.isfinite(alpha) or alpha < 0 or relevance.empty:
        raise DataContractError("weight strength must be finite and nonnegative")
    if not relevance.dropna().between(0, 1).all():
        raise DataContractError("relevance must be in [0, 1]")
    weights = 1 + alpha * relevance.fillna(0)
    return weights / weights.mean()
