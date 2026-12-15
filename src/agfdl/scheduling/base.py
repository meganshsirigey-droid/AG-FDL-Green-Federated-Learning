"""Scheduler interface: each round, choose which K clients train."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SelectionContext:
    """Everything a scheduler may look at when it picks clients for one round."""
    round_idx: int
    k: int
    carbon_intensity: np.ndarray   # [N] gCO2/kWh of each client's grid right now
    expected_co2: np.ndarray       # [N] g CO2 for one full local update right now
    expected_kwh: np.ndarray       # [N] kWh for one full local update (time-independent)
    staleness: np.ndarray          # [N] rounds since each client was last selected
    num_samples: np.ndarray        # [N]
    rng: np.random.Generator


class Scheduler:
    name = "base"

    def select(self, ctx: SelectionContext) -> list[int]:
        raise NotImplementedError

    def explain(self) -> dict:
        """Optional per-round diagnostics (e.g. fuzzy priorities), for logging and the demo."""
        return {}
