"""Convert raw carbon-intensity traces into clean hourly UTC CSVs.

Source: Wiesner et al., "Let's Wait Awhile: How Temporal Workload Shifting Can Reduce
Carbon Emissions in the Cloud", ACM Middleware 2021.
https://github.com/dos-group/lets-wait-awhile  (data/*_ci.csv)
  - Germany, Great Britain, France: ENTSO-E Transparency Platform
  - California: California ISO (CAISO)
Carbon intensity is in gCO2/kWh. It is derived from the generation mix using IPCC
life-cycle emission factors.

What this script does:
  1. Resample each trace (5/15/30-minute resolution) to hourly means.
  2. California timestamps are local Pacific time (its daily minimum is at ~11:00, when
     solar peaks), so we convert them to UTC. The ENTSO-E traces are treated as UTC.
  3. Keep calendar year 2020 (8784 hours, a leap year), and interpolate the few gaps.

Usage:  python experiments/prepare_carbon.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "carbon" / "raw"
OUT = ROOT / "data" / "carbon"

REGIONS = {
    # output name: (raw file, source timezone)
    "california": ("cal_ci.csv", "America/Los_Angeles"),
    "france": ("fr_ci.csv", "UTC"),
    "great_britain": ("gb_ci.csv", "UTC"),
    "germany": ("ger_ci.csv", "UTC"),
}


def load_hourly_utc(path: Path, tz: str) -> pd.Series:
    df = pd.read_csv(path, parse_dates=["Time"])
    s = df.set_index("Time")["Carbon Intensity"].astype(float)
    if tz != "UTC":
        s.index = s.index.tz_localize(tz, ambiguous="NaT", nonexistent="NaT")
        s = s[s.index.notna()]
        s.index = s.index.tz_convert("UTC")
    else:
        s.index = s.index.tz_localize("UTC")
    hourly = s.resample("1h").mean()
    full = pd.date_range("2020-01-01", "2020-12-31 23:00", freq="1h", tz="UTC")
    hourly = hourly.reindex(full).interpolate(limit_direction="both")
    return hourly


def main() -> None:
    for name, (fname, tz) in REGIONS.items():
        h = load_hourly_utc(RAW / fname, tz)
        out = pd.DataFrame({
            "timestamp_utc": h.index.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "carbon_intensity_g_per_kwh": h.values.round(2),
        })
        out.to_csv(OUT / f"{name}.csv", index=False)
        prof = h.groupby(h.index.hour).mean()
        print(f"{name:14s} hours={len(h)} mean={h.mean():6.1f} min={h.min():6.1f} "
              f"max={h.max():6.1f}  cleanest UTC hour={prof.idxmin():2d}")


if __name__ == "__main__":
    main()
