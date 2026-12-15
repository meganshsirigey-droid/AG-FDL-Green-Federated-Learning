"""Summary metrics computed from the per-round log."""
from __future__ import annotations

import numpy as np


def jain_index(x) -> float:
    """Jain's fairness index: (sum x)^2 / (n * sum x^2).

    It is 1.0 when every client participates equally, and 1/n when one client does
    everything.
    """
    x = np.asarray(x, dtype=float)
    if x.sum() == 0:
        return 0.0
    return float(x.sum() ** 2 / (len(x) * (x ** 2).sum()))


def rounds_to_target(acc_by_round: list[float], target: float) -> int | None:
    """First round (1-based) where accuracy reaches ``target``, or None if it never does."""
    for i, a in enumerate(acc_by_round):
        if a is not None and not np.isnan(a) and a >= target:
            return i + 1
    return None


def value_at_first(acc_by_round: list[float], cum_values: list[float], target: float) -> float | None:
    """Cumulative cost (e.g. gCO2) spent by the time accuracy first reaches ``target``."""
    r = rounds_to_target(acc_by_round, target)
    return None if r is None else float(cum_values[r - 1])
