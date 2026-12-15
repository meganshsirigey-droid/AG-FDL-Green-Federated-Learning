"""Regional carbon-intensity traces (hourly, UTC) and lookup by simulated time."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


class CarbonTraces:
    """Holds one hourly trace per region, aligned on the same UTC clock.

    ``intensity(region, hour)`` returns gCO2/kWh, where ``hour`` is an integer index into
    the trace (hour 0 = 2020-01-01 00:00 UTC). It wraps around at the end of the year.
    """

    def __init__(self, carbon_dir: str | Path, regions: list[str]):
        self.regions = list(regions)
        series = {}
        for r in self.regions:
            df = pd.read_csv(Path(carbon_dir) / f"{r}.csv")
            series[r] = df["carbon_intensity_g_per_kwh"].to_numpy(dtype=float)
            if r == self.regions[0]:
                self.timestamps = pd.to_datetime(df["timestamp_utc"]).to_numpy()
        lengths = {len(v) for v in series.values()}
        if len(lengths) != 1:
            raise ValueError(f"carbon traces have different lengths: {lengths}")
        self.n_hours = lengths.pop()
        self.matrix = np.stack([series[r] for r in self.regions])  # [R, H]
        self._idx = {r: i for i, r in enumerate(self.regions)}

    def intensity(self, region: str, hour: int) -> float:
        return float(self.matrix[self._idx[region], hour % self.n_hours])

    def intensity_by_client(self, regions: np.ndarray, hour: int) -> np.ndarray:
        """Vectorized lookup for many clients at once (regions: array of region names)."""
        idx = np.array([self._idx[r] for r in regions]) if not hasattr(self, "_cache_regions") \
            or self._cache_regions is not regions else self._cache_idx
        self._cache_regions, self._cache_idx = regions, idx
        return self.matrix[idx, hour % self.n_hours].astype(float)

    def snapshot(self, hour: int) -> dict[str, float]:
        """Carbon intensity of every region at one hour."""
        return {r: self.intensity(r, hour) for r in self.regions}

    def timestamp(self, hour: int) -> pd.Timestamp:
        return pd.Timestamp(self.timestamps[hour % self.n_hours])

    def stats(self) -> pd.DataFrame:
        return pd.DataFrame({
            "region": self.regions,
            "mean": self.matrix.mean(1), "min": self.matrix.min(1), "max": self.matrix.max(1),
        })


def start_hour_for_seed(seed: int, n_hours: int, rounds: int, hours_per_round: int) -> int:
    """Deterministic simulation start hour for a seed (always 00:00 UTC on some day).

    All strategies that share a seed also share the same start time, so they face exactly
    the same grid conditions.
    """
    rng = np.random.default_rng(10_000 + seed)
    max_day = (n_hours - rounds * hours_per_round) // 24 - 1
    return int(rng.integers(0, max_day)) * 24
