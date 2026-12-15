"""Uniform random client selection: the standard FedAvg baseline."""
from __future__ import annotations

from .base import Scheduler, SelectionContext


class RandomScheduler(Scheduler):
    name = "random"

    def select(self, ctx: SelectionContext) -> list[int]:
        n = len(ctx.num_samples)
        return sorted(ctx.rng.choice(n, size=ctx.k, replace=False).tolist())
