"""Run one AG-FDL experiment.

Examples:
  python experiments/run.py --exp configs/experiments/E1_fedavg.yaml --seed 0
  python experiments/run.py --exp configs/experiments/E6_full_fuzzy.yaml --quick
  python experiments/run.py --exp configs/experiments/E2_greedy.yaml --set fl.rounds=10
"""
from __future__ import annotations

import argparse

from _path import ROOT  # noqa: F401  (adds src/ to sys.path)
from agfdl.config import load_config, set_dotted
from agfdl.simulation import run_simulation


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    ap.add_argument("--exp", default=None, help="experiment override YAML")
    ap.add_argument("--quick", action="store_true", help="apply configs/quick.yaml (fast demo size)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. fl.rounds=10")
    ap.add_argument("--out", default=None, help="output dir (default results/runs/<name>_s<seed>)")
    args = ap.parse_args()

    quick = str(ROOT / "configs" / "quick.yaml") if args.quick else None
    cfg = load_config(args.config, quick, args.exp)
    if args.exp and args.quick:  # keep the experiment's name, but mark it as quick
        cfg["name"] = load_config(args.config, args.exp)["name"]
    for kv in args.set:
        k, v = kv.split("=", 1)
        set_dotted(cfg, k, v)
    sub = "quick" if args.quick else "runs"
    out = args.out or ROOT / "results" / sub / f"{cfg['name']}_s{args.seed}"
    run_simulation(cfg, args.seed, out_dir=out, project_root=ROOT)


if __name__ == "__main__":
    main()
