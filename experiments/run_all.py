"""Run every experiment x seed. Resumable: finished runs (metrics.json exists) are skipped.

  python experiments/run_all.py                 # full sweep -> results/runs/
  python experiments/run_all.py --quick         # small sweep -> results/quick/
  python experiments/run_all.py --only E1 E6 --seeds 0
  python experiments/run_all.py --dataset femnist   # FEMNIST sweep -> results/femnist/runs/
"""
from __future__ import annotations

import argparse
import sys
import time

from _path import ROOT  # noqa: F401
from agfdl.config import load_config
from agfdl.simulation import run_simulation

EXPERIMENTS = ["E1_fedavg", "E2_greedy", "E7_fuzzy", "E8_ea_only", "E4_compression",
               "E3_greedy_ea", "E5_full_greedy", "E6_full_fuzzy", "E9_fuzzy_comp",
               "E10_ga_fuzzy", "E11_ga_fuzzy_comp"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "femnist"])
    ap.add_argument("--only", nargs="*", default=None, help="experiment name prefixes, e.g. E1 E6")
    args = ap.parse_args()

    exps = [e for e in EXPERIMENTS if not args.only or any(e.startswith(p) for p in args.only)]
    sub = "quick" if args.quick else "runs"
    if args.dataset == "femnist":
        sub = "femnist/quick" if args.quick else "femnist/runs"
    ds_cfg = ROOT / "configs" / "femnist.yaml" if args.dataset == "femnist" else None
    todo = [(e, s) for s in args.seeds for e in exps]
    t0 = time.time()
    for i, (e, s) in enumerate(todo, 1):
        out = ROOT / "results" / sub / f"{e}_s{s}"
        if (out / "metrics.json").exists():
            print(f"[{i}/{len(todo)}] skip {e} seed {s} (done)")
            continue
        quick = ROOT / "configs" / "quick.yaml" if args.quick else None
        cfg = load_config(ROOT / "configs" / "base.yaml", ds_cfg, quick,
                          ROOT / "configs" / "experiments" / f"{e}.yaml")
        print(f"[{i}/{len(todo)}] {e} seed {s}  (elapsed {time.time()-t0:.0f}s)", flush=True)
        run_simulation(cfg, s, out_dir=out, project_root=ROOT)
        sys.stdout.flush()
    print(f"all done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
