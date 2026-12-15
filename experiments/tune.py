"""Sensitivity / tuning study on the VALIDATION split (configs/tuning.yaml).

Sweeps the fairness knobs of both schedulers and the energy-adaptive aggregation settings.
Writes results/tuning/tuning.csv. The defaults used in the final experiments are chosen
from this table, and the trade-off curve becomes a figure (make_plots.py).

  python experiments/tune.py                # all groups, seeds 10 and 11
  python experiments/tune.py --group greedy
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from _path import ROOT
from agfdl.config import deep_merge, load_config
from agfdl.simulation import run_simulation

GROUPS = {
    "baseline": [("fedavg", {"scheduler": {"name": "random"}})],
    "greedy": [(f"greedy_ms{ms}_cd{cd}", {"scheduler": {"name": "greedy", "max_staleness": ms, "cooldown": cd}})
               for ms, cd in [(10, 0), (10, 1), (10, 2), (10, 3), (6, 1), (6, 2)]],
    "fuzzy": [(f"fuzzy_ss{ss}", {"scheduler": {"name": "fuzzy", "staleness_scale": ss}})
              for ss in [0.75, 1.0, 1.5, 2.0]],
    "aggregation": [(f"ea_gmin{g}_b{b}_wl{int(wl)}",
                     {"scheduler": {"name": "random"},
                      "aggregation": {"name": "energy_adaptive", "g_min": g, "b": b, "adaptive_workload": wl}})
                    for g, b, wl in [(0.3, 0.5, True), (0.5, 0.5, True), (0.7, 0.5, True), (0.5, 0.0, True),
                                     (1.0, 0.5, False)]],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", nargs="*", default=list(GROUPS))
    ap.add_argument("--seeds", type=int, nargs="*", default=[10, 11])
    args = ap.parse_args()
    out_root = ROOT / "results" / "tuning"
    base = load_config(ROOT / "configs" / "base.yaml", ROOT / "configs" / "tuning.yaml")
    for grp in args.group:
        for name, ov in GROUPS[grp]:
            for s in args.seeds:
                out = out_root / f"{name}_s{s}"
                if (out / "metrics.json").exists():
                    continue
                cfg = deep_merge(base, ov)
                cfg["name"] = name
                run_simulation(cfg, s, out_dir=out, project_root=ROOT, verbose=False)
                m = json.loads((out / "metrics.json").read_text())
                print(f"{grp:12s} {name:24s} s{s}  val_acc={m['final_accuracy_last3']:.2f}  "
                      f"CO2={m['total_co2_g']:.2f}  Jain={m['jain_index']:.3f}", flush=True)
    rows = []
    for p in sorted(out_root.glob("*/metrics.json")):
        m = json.loads(p.read_text())
        rows.append({"name": m["name"], "seed": m["seed"], "val_acc": m["final_accuracy_last3"],
                     "co2_g": m["total_co2_g"], "kwh": m["total_kwh"], "jain": m["jain_index"],
                     "mean_ci": m["mean_ci_selected"]})
    df = pd.DataFrame(rows)
    df.to_csv(out_root / "tuning_runs.csv", index=False)
    g = df.groupby("name").mean(numeric_only=True).drop(columns="seed")
    base_co2 = g.loc["fedavg", "co2_g"] if "fedavg" in g.index else float("nan")
    base_acc = g.loc["fedavg", "val_acc"] if "fedavg" in g.index else float("nan")
    g["co2_change_pct"] = 100 * (g["co2_g"] / base_co2 - 1)
    g["acc_change_pts"] = g["val_acc"] - base_acc
    g.round(3).to_csv(out_root / "tuning.csv")
    print(g.round(3).sort_values("co2_change_pct").to_string())


if __name__ == "__main__":
    main()
