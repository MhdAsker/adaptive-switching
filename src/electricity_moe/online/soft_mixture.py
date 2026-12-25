"""Score mixtures and delayed fixed-share exponential weights."""

import numpy as np

from electricity_moe.regimes.gating import softmax


def normalize(values: np.ndarray) -> np.ndarray:
    total = values.sum()
    return values / total if total else np.zeros(len(values))


def mixture_weights(
    scores: np.ndarray,
    available: np.ndarray,
    previous: np.ndarray | None,
    *,
    temperature: float,
    smoothing: float,
    floor: float,
) -> np.ndarray:
    q = softmax(scores, temperature, available)
    if not available.any():
        return q
    if previous is not None:
        supported = normalize(np.where(available, previous, 0.0))
        if supported.sum() > 0:
            q = (1 - smoothing) * supported + smoothing * q
    return q * (1 - floor * available.sum()) + floor * available


def hedge_update(
    weights: np.ndarray,
    errors: np.ndarray,
    scale: float,
    rate: float,
    share: float,
) -> np.ndarray:
    known = np.isfinite(errors)
    if not known.any():
        return weights
    loss = np.clip(np.abs(errors[known]) / scale, 0, 5)
    filled = np.full(len(weights), loss.mean())
    filled[known] = loss
    posterior = softmax(np.log(np.maximum(weights, 1e-300)) - rate * filled, 1.0)
    return (1 - share) * posterior + share / len(weights)
