"""Aggregate per-run metrics into the results tables (mean ± std over seeds).

  python experiments/make_tables.py            # results/runs   -> results/tables
  python experiments/make_tables.py --quick    # results/quick  -> results/tables_quick
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from _path import ROOT

LABELS = {
    "E1_fedavg": "FedAvg (baseline)",
    "E2_greedy": "+ Carbon-aware scheduling (greedy)",
    "E7_fuzzy": "+ Carbon-aware scheduling (fuzzy)",
    "E8_ea_only": "+ Energy-adaptive aggregation",
    "E4_compression": "+ Compression (top-k + int8)",
    "E3_greedy_ea": "Greedy + energy-adaptive",
    "E5_full_greedy": "AG-FDL full (greedy)",
    "E6_full_fuzzy": "AG-FDL full (fuzzy)",
    "E9_fuzzy_comp": "AG-FDL recommended (fuzzy + compression)",
    "E10_ga_fuzzy": "+ GA-tuned fuzzy scheduling",
    "E11_ga_fuzzy_comp": "GA-tuned fuzzy + compression",
}
ORDER = list(LABELS)
METRICS = ["final_accuracy_last3", "best_accuracy", "total_kwh", "total_co2_g", "total_mb",
           "compute_kwh", "comm_kwh", "mean_ci_selected", "jain_index", "rounds_to_target",
           "co2_to_target_g", "clients_never_selected"]


def load_runs(sub: str) -> pd.DataFrame:
    rows = []
    for p in sorted((ROOT / "results" / sub).glob("*/metrics.json")):
        m = json.loads(p.read_text())
        rows.append({k: m.get(k) for k in ["name", "seed", *METRICS]})
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.astype({k: float for k in METRICS})
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("name")
    mean, std, n = g[METRICS].mean(), g[METRICS].std(ddof=1).fillna(0.0), g.size()
    base = mean.loc["E1_fedavg"] if "E1_fedavg" in mean.index else None
    out = []
    for name in [o for o in ORDER if o in mean.index]:
        r = {"experiment": name, "label": LABELS[name], "seeds": int(n[name])}
        for k in METRICS:
            r[f"{k}_mean"], r[f"{k}_std"] = mean.loc[name, k], std.loc[name, k]
        if base is not None:
            r["co2_change_pct"] = 100 * (mean.loc[name, "total_co2_g"] / base["total_co2_g"] - 1)
            r["kwh_change_pct"] = 100 * (mean.loc[name, "total_kwh"] / base["total_kwh"] - 1)
            r["mb_change_pct"] = 100 * (mean.loc[name, "total_mb"] / base["total_mb"] - 1)
            r["acc_change_pts"] = mean.loc[name, "final_accuracy_last3"] - base["final_accuracy_last3"]
        out.append(r)
    return pd.DataFrame(out)


def pm(m, s, fmt):
    return f"{m:{fmt}} ± {s:{fmt}}"


def to_markdown(s: pd.DataFrame) -> str:
    hdr = ("| Experiment | Accuracy (%) | Δ acc (pts) | Energy (kWh) | CO₂ (g) | Δ CO₂ | "
           "Comm (MB) | Δ MB | Avg grid CI (g/kWh) | Jain | Rounds→target |\n"
           "|---|---|---|---|---|---|---|---|---|---|---|\n")
    lines = []
    for _, r in s.iterrows():
        rtt = "—" if np.isnan(r["rounds_to_target_mean"]) else f"{r['rounds_to_target_mean']:.0f}"
        lines.append(
            f"| {r['label']} | {pm(r['final_accuracy_last3_mean'], r['final_accuracy_last3_std'], '.2f')} | "
            f"{r.get('acc_change_pts', 0):+.2f} | {pm(r['total_kwh_mean'], r['total_kwh_std'], '.4f')} | "
            f"{pm(r['total_co2_g_mean'], r['total_co2_g_std'], '.1f')} | {r.get('co2_change_pct', 0):+.1f}% | "
            f"{r['total_mb_mean']:.0f} | {r.get('mb_change_pct', 0):+.1f}% | {r['mean_ci_selected_mean']:.0f} | "
            f"{r['jain_index_mean']:.3f} | {rtt} |")
    return hdr + "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "femnist"])
    args = ap.parse_args()
    sub = "quick" if args.quick else "runs"
    sfx = "_quick" if args.quick else ""
    if args.dataset == "femnist":
        sub, sfx = "femnist/" + sub, "_femnist" + sfx
    df = load_runs(sub)
    if df.empty:
        raise SystemExit(f"no runs found in results/{sub}")
    s = summarize(df)
    out = ROOT / "results" / ("tables" + sfx)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "all_runs.csv", index=False)
    s.to_csv(out / "summary.csv", index=False)
    md = to_markdown(s)
    (out / "summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
