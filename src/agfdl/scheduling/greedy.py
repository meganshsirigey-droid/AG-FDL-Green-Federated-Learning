"""Carbon-aware greedy selection with two fairness rules.

1. Cooldown: a client selected in the last ``cooldown`` rounds may not be picked again
   (unless there are not enough other clients). This stops the same green clients from
   training every single round.
2. Max staleness: any client idle for >= ``max_staleness`` rounds is force-selected,
   most stale first (at most K). This bounds how long a client on a dirty grid can be left out.
3. The remaining slots go to the eligible clients with the lowest expected CO2 for one
   update right now (grid carbon intensity x the device's energy per update).

Without rules 1 and 2, the clients on the cleanest grid (e.g. nuclear-heavy France) are
picked almost every round, and the global model mostly learns their (non-IID) data.
"""
from __future__ import annotations

import numpy as np

from .base import Scheduler, SelectionContext


class GreedyCarbonScheduler(Scheduler):
    name = "greedy"

    def __init__(self, max_staleness: int = 10, cooldown: int = 0):
        self.max_staleness = max_staleness
        self.cooldown = cooldown
        self._last: dict = {}

    def select(self, ctx: SelectionContext) -> list[int]:
        n = len(ctx.expected_co2)
        chosen: list[int] = []
        if self.max_staleness and self.max_staleness > 0:
            stale = [i for i in range(n) if ctx.staleness[i] >= self.max_staleness]
            stale.sort(key=lambda i: (-ctx.staleness[i], ctx.expected_co2[i]))
            chosen = stale[:ctx.k]
        forced = len(chosen)
        by_co2 = [int(i) for i in np.argsort(ctx.expected_co2, kind="stable") if i not in chosen]
        eligible = [i for i in by_co2 if ctx.staleness[i] > self.cooldown]
        cooling = [i for i in by_co2 if ctx.staleness[i] <= self.cooldown]
        chosen += (eligible + cooling)[:ctx.k - len(chosen)]
        self._last = {"forced": forced}
        return sorted(chosen)

    def explain(self) -> dict:
        return self._last
