"""Normalize Phase 2 relevance without estimating regime probabilities."""

import numpy as np

from electricity_moe.online.event_queue import FEATURE_COUNT


def softmax(scores: np.ndarray, temperature: float, mask: np.ndarray | None = None):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    valid = np.isfinite(scores)
    if mask is not None:
        valid &= mask
    weights = np.zeros(len(scores))
    if valid.any():
        good = scores[valid]
        weights[valid] = np.exp(np.clip((good - good.max()) / temperature, -745, 0))
        weights /= weights.sum()
    return weights


def fundamental_gating(relevance: tuple[float | None, ...], temperature: float):
    observed = [r for r in relevance if r is not None]
    neutral = sum(observed) / len(observed) if observed else 0.0
    if len(relevance) != FEATURE_COUNT:
        raise ValueError("expected one relevance score per expert")
    return softmax(np.array([neutral if r is None else r for r in relevance]), temperature)
