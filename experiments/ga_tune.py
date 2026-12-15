"""Genetic algorithm that tunes the fuzzy scheduler's membership functions (the CI extension).

What is evolved (6 real-valued genes; the 18 rules and the output sets stay fixed):

    carbon    [c1, c2]  gCO2/kWh  where "clean" ends / "dirty" begins
    energy    [e1, e2]  0..1      where "efficient" ends / "power-hungry" begins
    staleness [s1, s2]  rounds    where "fresh" ends / "stale" begins

Each pair defines three overlapping terms (a Ruspini partition, see fuzzy.ruspini_terms), so
every individual is still a readable fuzzy system, e.g. "clean means below 90 g/kWh".

Fitness (higher is better), measured by one FL run on the VALIDATION split (configs/tuning.yaml,
seed 10, common random numbers for all individuals):

    fitness = CO2 saving vs FedAvg (%)  -  10 * max(0, accuracy drop vs FedAvg - 1 point)

i.e. CO2 savings count fully while accuracy stays within 1 point of FedAvg; each further point
lost costs 10 percentage points of CO2 saving. The test set is never used.

GA: population 8, 5 generations, tournament selection (size 2), BLX-0.3 crossover, Gaussian
mutation (10% of the gene range, p = 0.3 per gene), 2 elites. The initial population contains
the hand-designed system (approximated in this encoding). Evaluations are cached in
results/ga/evals.jsonl, so the run can be stopped and resumed. Afterwards the 3 best distinct
individuals are re-evaluated on seed 11 and the best mean fitness wins.

    python experiments/ga_tune.py
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from _path import ROOT
from agfdl.config import deep_merge, load_config
from agfdl.simulation import run_simulation

GENES = ["c1", "c2", "e1", "e2", "s1", "s2"]
LOW = np.array([30.0, 150.0, 0.05, 0.50, 0.5, 4.0])
HIGH = np.array([250.0, 550.0, 0.50, 0.95, 4.0, 16.0])
HAND = np.array([100.0, 350.0, 0.25, 0.75, 1.0, 8.0])   # hand-designed sets in this encoding
OUT = ROOT / "results" / "ga"


def repair(g: np.ndarray) -> np.ndarray:
    g = np.clip(g, LOW, HIGH)
    for i in (0, 2, 4):                                    # keep each pair ordered, with a gap
        gap = 0.1 * (HIGH[i + 1] - LOW[i])
        if g[i + 1] < g[i] + gap:
            g[i + 1] = min(HIGH[i + 1], g[i] + gap)
            g[i] = min(g[i], g[i + 1] - gap)
    return np.round(g, 3)


def to_params(g: np.ndarray) -> dict:
    return {"carbon": [float(g[0]), float(g[1])], "energy": [float(g[2]), float(g[3])],
            "staleness": [float(g[4]), float(g[5])]}


def key(g: np.ndarray, seed: int) -> str:
    return f"{seed}:" + ",".join(f"{v:.3f}" for v in g)


class Evaluator:
    def __init__(self):
        OUT.mkdir(parents=True, exist_ok=True)
        self.log = OUT / "evals.jsonl"
        self.cache = {}
        if self.log.exists():
            for line in self.log.read_text().splitlines():
                r = json.loads(line)
                self.cache[r["key"]] = r
        self.base = load_config(ROOT / "configs" / "base.yaml", ROOT / "configs" / "tuning.yaml")
        self.ref = {s: json.loads((ROOT / "results" / "tuning" / f"fedavg_s{s}" / "metrics.json").read_text())
                    for s in (10, 11)}

    def __call__(self, g: np.ndarray, seed: int = 10, gen: int = -1) -> dict:
        k = key(g, seed)
        if k in self.cache:
            return self.cache[k]
        cfg = deep_merge(self.base, {"name": "ga", "scheduler": {"name": "fuzzy", "mf_params": to_params(g)}})
        t0 = time.time()
        m = run_simulation(cfg, seed, project_root=ROOT, verbose=False)
        ref = self.ref[seed]
        saving = 100 * (1 - m["total_co2_g"] / ref["total_co2_g"])
        drop = ref["final_accuracy_last3"] - m["final_accuracy_last3"]
        r = {"key": k, "seed": seed, "gen": gen, "genome": g.tolist(), "val_acc": m["final_accuracy_last3"],
             "co2_g": m["total_co2_g"], "co2_saving_pct": saving, "acc_drop_pts": drop,
             "jain": m["jain_index"], "fitness": saving - 10 * max(0.0, drop - 1.0),
             "seconds": round(time.time() - t0)}
        with open(self.log, "a") as f:
            f.write(json.dumps(r) + "\n")
        self.cache[k] = r
        print(f"  gen {gen} {np.round(g, 2).tolist()}  acc={r['val_acc']:.2f} (drop {drop:+.2f})  "
              f"CO2 -{saving:.1f}%  Jain={r['jain']:.2f}  fitness={r['fitness']:.2f}", flush=True)
        return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", type=int, default=8)
    ap.add_argument("--gens", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0, help="GA random seed")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    ev = Evaluator()
    span = HIGH - LOW

    pop = [repair(HAND.copy())] + [repair(LOW + rng.random(6) * span) for _ in range(args.pop - 1)]
    history = []
    for gen in range(args.gens):
        res = [ev(g, 10, gen) for g in pop]
        fit = np.array([r["fitness"] for r in res])
        order = np.argsort(-fit)
        history.append({"gen": gen, "best": float(fit.max()), "mean": float(fit.mean()),
                        "best_genome": pop[order[0]].tolist()})
        print(f"[gen {gen}] best fitness {fit.max():.2f}  mean {fit.mean():.2f}  "
              f"best {np.round(pop[order[0]], 2).tolist()}", flush=True)
        if gen == args.gens - 1:
            break
        new = [pop[order[0]], pop[order[1]]]                       # elitism
        while len(new) < args.pop:
            def tour():
                a, b = rng.choice(len(pop), 2, replace=False)
                return pop[a] if fit[a] >= fit[b] else pop[b]
            p1, p2 = tour(), tour()
            lo, hi = np.minimum(p1, p2), np.maximum(p1, p2)       # BLX-alpha crossover
            d = hi - lo
            child = lo - 0.3 * d + rng.random(6) * (1.6 * d)
            mut = rng.random(6) < 0.3                               # Gaussian mutation
            child = child + mut * rng.normal(0, 0.1 * span)
            new.append(repair(child))
        pop = new

    # robustness check: re-evaluate the 3 best distinct individuals on a second seed
    seen, top = set(), []
    for r in sorted((r for r in ev.cache.values() if r["seed"] == 10), key=lambda r: -r["fitness"]):
        k = tuple(r["genome"])
        if k not in seen:
            seen.add(k)
            top.append(np.array(r["genome"]))
        if len(top) == 3:
            break
    final = []
    for g in top:
        a, b = ev(g, 10, -1), ev(g, 11, -1)
        final.append({"genome": g.tolist(), "params": to_params(g),
                      "fitness_mean": (a["fitness"] + b["fitness"]) / 2,
                      "co2_saving_mean": (a["co2_saving_pct"] + b["co2_saving_pct"]) / 2,
                      "acc_drop_mean": (a["acc_drop_pts"] + b["acc_drop_pts"]) / 2,
                      "jain_mean": (a["jain"] + b["jain"]) / 2})
    hand = [ev(repair(HAND.copy()), s, -1) for s in (10, 11)]
    best = max(final, key=lambda f: f["fitness_mean"])
    summary = {"genes": GENES, "low": LOW.tolist(), "high": HIGH.tolist(), "history": history,
               "top3_two_seeds": final, "best": best,
               "hand_designed_two_seeds": {"fitness_mean": np.mean([h["fitness"] for h in hand]),
                                           "co2_saving_mean": np.mean([h["co2_saving_pct"] for h in hand]),
                                           "acc_drop_mean": np.mean([h["acc_drop_pts"] for h in hand])},
               "evaluations": len(ev.cache)}
    (OUT / "ga_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary["best"], indent=2))


if __name__ == "__main__":
    main()
