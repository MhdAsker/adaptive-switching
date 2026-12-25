"""Hard expert selection with explicit switching costs and hysteresis."""

import numpy as np


def select_expert(
    scores: np.ndarray,
    available: np.ndarray,
    previous: int | None,
    *,
    penalty: float,
    hysteresis: float,
    min_hold_met: bool,
    drift: bool,
) -> tuple[int | None, str, np.ndarray]:
    costs = np.zeros(len(scores))
    if not available.any():
        return None, "no_expert_available", costs
    valid_previous = previous is not None and bool(available[previous])
    if valid_previous:
        costs[:] = penalty
        costs[previous] = 0.0
    candidate = int(np.argmax(np.where(available, scores - costs, -np.inf)))
    if not valid_previous:
        return candidate, "initial_selection" if previous is None else "missing_incumbent", costs
    if candidate == previous:
        return candidate, "incumbent_highest_penalized_score", costs
    if not min_hold_met and not drift:
        return previous, "minimum_holding_period", costs
    if scores[candidate] - costs[candidate] - scores[previous] <= hysteresis:
        return previous, "hysteresis", costs
    return candidate, "drift_response" if drift else "score_improvement", costs
