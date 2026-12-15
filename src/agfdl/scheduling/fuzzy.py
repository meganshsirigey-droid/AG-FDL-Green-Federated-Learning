"""Hierarchical fuzzy-logic client scheduler (Mamdani inference): the computational-intelligence part.

Why fuzzy logic? Choosing a client trades off criteria that conflict and are naturally
vague: "the grid is fairly clean", "the device is a bit power-hungry", "it hasn't trained
in a while". A fuzzy system reasons directly with such linguistic terms, blends them
smoothly instead of using hard thresholds, needs no training data, and every decision can
be explained by the rules that fired.

Why two stages (a hierarchical fuzzy system)? With 3 inputs x 3 terms, a flat rule base
needs up to 27 rules. Splitting the problem into two 2-input systems needs only 9 + 9 = 18
rules, and each stage has a clear meaning:

  Stage 1  GREENNESS  = FIS1(carbon intensity, device energy)   "how clean is an update from this client right now?"
  Stage 2  PRIORITY   = FIS2(greenness, staleness)              "should it train this round, given how long it has waited?"

Stage 2 is what makes the scheduler fair. A client that has waited a long time (stale)
outranks a green client that has just trained (fresh). Green clients therefore rotate
often, and clients on dirty grids still participate regularly (or when their grid gets
cleaner). Waiting longer can only raise a client's priority (unit-tested).

Inference: AND = min, implication = min (clipping), aggregation = max,
defuzzification = centroid. The K clients with the highest priority are selected.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from .base import Scheduler, SelectionContext


# ---------------------------------------------------------------- membership functions
def trimf(x, a: float, b: float, c: float):
    x = np.asarray(x, dtype=float)
    left = (x - a) / (b - a) if b > a else (x >= b).astype(float)
    right = (c - x) / (c - b) if c > b else (x <= b).astype(float)
    return np.clip(np.minimum(left, right), 0.0, 1.0)


def trapmf(x, a: float, b: float, c: float, d: float):
    x = np.asarray(x, dtype=float)
    left = np.ones_like(x) if b <= a else (x - a) / (b - a)
    right = np.ones_like(x) if d <= c else (d - x) / (d - c)
    return np.clip(np.minimum(np.minimum(left, 1.0), right), 0.0, 1.0)


def mf(x, spec: list[float]):
    """Triangle for 3 parameters, trapezoid for 4."""
    return trimf(x, *spec) if len(spec) == 3 else trapmf(x, *spec)


# ------------------------------------------------------------- knowledge base (stage 1)
GREEN_TERMS = {"low": [0, 0, 0.15, 0.45], "medium": [0.2, 0.5, 0.8], "high": [0.55, 0.85, 1, 1]}

STAGE1_SETS = {
    "carbon": {"universe": [0, 600], "label": "grid carbon intensity (gCO₂/kWh)",
               "terms": {"low": [0, 0, 80, 200], "medium": [100, 225, 350], "high": [250, 400, 600, 600]}},
    "energy": {"universe": [0, 1], "label": "device energy per update (0 = most efficient in fleet, 1 = least)",
               "terms": {"low": [0, 0, 0.25, 0.5], "medium": [0.25, 0.5, 0.75], "high": [0.5, 0.75, 1, 1]}},
    "greenness": {"universe": [0, 1], "label": "greenness", "terms": GREEN_TERMS},
}
# rule = ([(input, term), ...], output_term); antecedents are AND-ed
STAGE1_RULES = [
    ([("carbon", "low"), ("energy", "low")], "high"),
    ([("carbon", "low"), ("energy", "medium")], "high"),
    ([("carbon", "low"), ("energy", "high")], "medium"),
    ([("carbon", "medium"), ("energy", "low")], "medium"),
    ([("carbon", "medium"), ("energy", "medium")], "medium"),
    ([("carbon", "medium"), ("energy", "high")], "low"),
    ([("carbon", "high"), ("energy", "low")], "low"),
    ([("carbon", "high"), ("energy", "medium")], "low"),
    ([("carbon", "high"), ("energy", "high")], "low"),
]

# ------------------------------------------------------------- knowledge base (stage 2)
STAGE2_SETS = {
    "greenness": {"universe": [0, 1], "label": "greenness (from stage 1)", "terms": GREEN_TERMS},
    "staleness": {"universe": [0, 20], "label": "staleness (rounds since last selected)",
                  "terms": {"fresh": [0, 0, 1, 4], "waiting": [1, 4, 8], "stale": [4, 8, 20, 20]}},
    "priority": {"universe": [0, 1], "label": "selection priority",
                 "terms": {"very_low": [0, 0, 0.2], "low": [0.05, 0.25, 0.45], "medium": [0.3, 0.5, 0.7],
                           "high": [0.55, 0.75, 0.95], "very_high": [0.8, 1, 1]}},
}
STAGE2_RULES = [
    ([("greenness", "high"), ("staleness", "fresh")], "medium"),
    ([("greenness", "high"), ("staleness", "waiting")], "high"),
    ([("greenness", "high"), ("staleness", "stale")], "very_high"),
    ([("greenness", "medium"), ("staleness", "fresh")], "low"),
    ([("greenness", "medium"), ("staleness", "waiting")], "medium"),
    ([("greenness", "medium"), ("staleness", "stale")], "high"),
    ([("greenness", "low"), ("staleness", "fresh")], "very_low"),
    ([("greenness", "low"), ("staleness", "waiting")], "low"),
    ([("greenness", "low"), ("staleness", "stale")], "high"),
]


def rule_to_text(rule, output: str) -> str:
    ants, out = rule
    return "IF " + " AND ".join(f"{v} is {t.upper()}" for v, t in ants) + f" THEN {output} is {out.upper()}"


# ------------------------------------------------------------------------ the engine
@dataclass
class FISResult:
    value: float                                   # crisp (defuzzified) output
    firing: list[float]                            # firing strength of each rule
    memberships: dict[str, dict[str, float]]       # fuzzified inputs
    aggregated: np.ndarray = field(repr=False)     # aggregated output fuzzy set


class MamdaniFIS:
    """A small, dependency-free Mamdani fuzzy inference system with one output."""

    def __init__(self, sets: dict, rules: list, output: str, resolution: int = 201):
        self.sets, self.rules, self.output = sets, rules, output
        lo, hi = sets[output]["universe"]
        self.y = np.linspace(lo, hi, resolution)
        self.out_mfs = {t: mf(self.y, s) for t, s in sets[output]["terms"].items()}

    def fuzzify(self, inputs: dict[str, float]) -> dict[str, dict[str, float]]:
        out = {}
        for var, x in inputs.items():
            lo, hi = self.sets[var]["universe"]
            xc = float(np.clip(x, lo, hi))
            out[var] = {t: float(mf(xc, s)) for t, s in self.sets[var]["terms"].items()}
        return out

    def infer(self, **inputs: float) -> FISResult:
        mu = self.fuzzify(inputs)
        agg = np.zeros_like(self.y)
        firing = []
        for ants, out_term in self.rules:
            w = min(mu[v][t] for v, t in ants)                                  # AND = min
            firing.append(w)
            if w > 0:
                agg = np.maximum(agg, np.minimum(w, self.out_mfs[out_term]))   # clip, then max
        value = float((agg * self.y).sum() / agg.sum()) if agg.sum() > 0 else float(self.y.mean())
        return FISResult(value, firing, mu, agg)                                # centroid


@dataclass
class GreenFuzzyResult:
    priority: float
    greenness: float
    stage1: FISResult
    stage2: FISResult


def ruspini_terms(p1: float, p2: float, lo: float, hi: float) -> dict:
    """Three overlapping terms (low / medium / high) defined by two breakpoints p1 < p2.

    low = 1 below p1, medium peaks halfway between p1 and p2, high = 1 above p2, and the three
    memberships always sum to 1 (a Ruspini partition). This is the 2-gene-per-variable encoding
    tuned by the genetic algorithm (experiments/ga_tune.py).
    """
    m = (p1 + p2) / 2.0
    return {"low": [lo, lo, p1, m], "medium": [p1, m, p2], "high": [m, p2, hi, hi]}


def sets_from_genome(mf_params: dict) -> tuple[dict, dict]:
    """Build stage-1 and stage-2 input sets from GA parameters.

    mf_params = {"carbon": [c1, c2], "energy": [e1, e2], "staleness": [s1, s2]}; missing keys
    keep the hand-designed sets. Rules and output sets are never changed, so the system stays
    readable: the GA only learns what "clean", "efficient" and "stale" mean numerically.
    """
    s1, s2 = copy.deepcopy(STAGE1_SETS), copy.deepcopy(STAGE2_SETS)
    if "carbon" in mf_params:
        s1["carbon"]["terms"] = ruspini_terms(*mf_params["carbon"], 0, 600)
    if "energy" in mf_params:
        s1["energy"]["terms"] = ruspini_terms(*mf_params["energy"], 0, 1)
    if "staleness" in mf_params:
        t = ruspini_terms(*mf_params["staleness"], 0, 20)
        s2["staleness"]["terms"] = {"fresh": t["low"], "waiting": t["medium"], "stale": t["high"]}
    return s1, s2


class GreenFuzzySystem:
    """The two-stage system: (carbon, energy) -> greenness, then (greenness, staleness) -> priority.

    ``staleness_scale`` stretches the staleness terms. 1.0 = default; 2.0 = clients may wait
    twice as long before the fairness rules kick in (greener, but less fair).
    ``mf_params`` (optional) replaces the input membership functions with GA-tuned ones.
    """

    def __init__(self, staleness_scale: float = 1.0, mf_params: dict | None = None):
        self.staleness_scale = staleness_scale
        stage1_sets, s2 = (sets_from_genome(mf_params) if mf_params
                           else (STAGE1_SETS, copy.deepcopy(STAGE2_SETS)))
        s2["staleness"]["terms"] = {t: [v * staleness_scale if v < 20 else v for v in spec]
                                    for t, spec in s2["staleness"]["terms"].items()}
        self.stage1 = MamdaniFIS(stage1_sets, STAGE1_RULES, "greenness")
        self.stage2 = MamdaniFIS(s2, STAGE2_RULES, "priority")

    def infer(self, carbon: float, energy: float, staleness: float) -> GreenFuzzyResult:
        r1 = self.stage1.infer(carbon=carbon, energy=energy)
        r2 = self.stage2.infer(greenness=r1.value, staleness=staleness)
        return GreenFuzzyResult(r2.value, r1.value, r1, r2)


def normalize_energy(expected_kwh: np.ndarray) -> np.ndarray:
    """Min-max scale device energy across the fleet: 0 = most efficient client, 1 = least."""
    lo, hi = float(expected_kwh.min()), float(expected_kwh.max())
    return np.zeros_like(expected_kwh) if hi - lo < 1e-15 else (expected_kwh - lo) / (hi - lo)


class FuzzyScheduler(Scheduler):
    name = "fuzzy"

    def __init__(self, staleness_scale: float = 1.0, mf_params: dict | None = None):
        self.fis = GreenFuzzySystem(staleness_scale, mf_params)
        self._last: dict = {}

    def select(self, ctx: SelectionContext) -> list[int]:
        e_norm = normalize_energy(ctx.expected_kwh)
        res = [self.fis.infer(ctx.carbon_intensity[i], e_norm[i], ctx.staleness[i]) for i in range(len(e_norm))]
        prio = np.array([r.priority for r in res])
        # highest priority first; ties go to the client that has waited longer, then the lower CO2
        order = np.lexsort((ctx.expected_co2, -ctx.staleness, -np.round(prio, 6)))
        chosen = sorted(int(i) for i in order[:ctx.k])
        self._last = {"priority": prio.round(4).tolist(), "greenness": [round(r.greenness, 4) for r in res]}
        return chosen

    def explain(self) -> dict:
        return self._last
