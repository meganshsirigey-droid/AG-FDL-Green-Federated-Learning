"""Publication-quality figures (PNG + PDF) from the results.

  python experiments/make_plots.py            # results/runs  -> results/plots
  python experiments/make_plots.py --quick    # results/quick -> results/plots_quick
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _path import ROOT  # noqa: E402
from agfdl.carbon import CarbonTraces  # noqa: E402
from agfdl.scheduling.fuzzy import STAGE1_SETS, STAGE2_SETS, GreenFuzzySystem, mf  # noqa: E402
from make_tables import LABELS, ORDER  # noqa: E402

# Fixed categorical slots: colour follows the experiment, never its rank.
COLORS = {
    "E1_fedavg": "#2a78d6", "E2_greedy": "#eb6834", "E7_fuzzy": "#1baf7a", "E8_ea_only": "#eda100",
    "E4_compression": "#e87ba4", "E3_greedy_ea": "#008300", "E5_full_greedy": "#6250d6",
    "E6_full_fuzzy": "#e34948", "E9_fuzzy_comp": "#52514e",
    "E10_ga_fuzzy": "#0d6b4a", "E11_ga_fuzzy_comp": "#a3a29c",   # darker / lighter variants of their parents
}
REGION_COLORS = {"california": "#eda100", "france": "#2a78d6", "great_britain": "#1baf7a",
                 "germany": "#52514e"}
REGION_NAMES = {"california": "California", "france": "France", "great_britain": "Great Britain",
                "germany": "Germany"}
MAIN = ["E1_fedavg", "E2_greedy", "E7_fuzzy", "E6_full_fuzzy", "E9_fuzzy_comp"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.labelcolor": INK2,
    "axes.edgecolor": "#b5b4ae", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": INK2,
    "ytick.color": INK2, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "lines.linewidth": 2.0,
})


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)


def load_curves(sub):
    curves = {}
    for p in sorted((ROOT / "results" / sub).glob("*/per_round.csv")):
        m = json.loads((p.parent / "metrics.json").read_text())
        curves.setdefault(m["name"], []).append(pd.read_csv(p))
    return curves


def mean_std(dfs, col):
    a = np.stack([d[col].to_numpy(dtype=float) for d in dfs])
    return a.mean(0), a.std(0)


def plot_carbon(out):
    regions = ["california", "france", "great_britain", "germany"]
    tr = CarbonTraces(ROOT / "data" / "carbon", regions)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
    start = 24 * 160  # one week in June 2020
    hrs = np.arange(start, start + 24 * 7)
    ts = pd.to_datetime(tr.timestamps[hrs])
    for i, r in enumerate(regions):
        axes[0].plot(ts, tr.matrix[i, hrs], color=REGION_COLORS[r], label=REGION_NAMES[r])
        prof = tr.matrix[i].reshape(-1, 24).mean(0)
        axes[1].plot(range(24), prof, color=REGION_COLORS[r], marker="o", markersize=3)
        axes[1].annotate(REGION_NAMES[r], (23, prof[-1]), xytext=(4, 0), textcoords="offset points",
                         va="center", fontsize=9, color=INK2)
    import matplotlib.dates as mdates
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axes[0].set_title("Grid carbon intensity, one week (June 2020)")
    axes[0].set_ylabel("gCO₂ / kWh")
    axes[0].legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    axes[1].set_title("Average by hour of day (UTC), 2020")
    axes[1].set_xlabel("hour (UTC)")
    axes[1].set_xticks([0, 6, 12, 18, 23])
    fig.text(0.01, -0.08, "Source: Wiesner et al. 2021 (ENTSO-E, CAISO), hourly, converted to UTC.",
             fontsize=8, color=INK2)
    save(fig, out, "carbon_traces")


def plot_curves(curves, out, ycol, ylabel, title, name, exps=MAIN):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for e in [x for x in exps if x in curves]:
        x = curves[e][0]["round"].to_numpy()
        m, s = mean_std(curves[e], ycol)
        ok = ~np.isnan(m)                       # FEMNIST is evaluated every 10 rounds
        x, m, s = x[ok], m[ok], s[ok]
        ax.plot(x, m, color=COLORS[e], label=LABELS[e])
        ax.fill_between(x, m - s, m + s, color=COLORS[e], alpha=0.15, linewidth=0)
    ax.set_xlabel("FL round (1 round = 1 simulated hour)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=9)
    save(fig, out, name)


def plot_acc_vs_co2(curves, out):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for e in [x for x in MAIN if x in curves]:
        cx, _ = mean_std(curves[e], "cum_co2_g")
        ay, _ = mean_std(curves[e], "accuracy")
        ok = ~np.isnan(ay)
        cx, ay = cx[ok], ay[ok]
        ax.plot(cx, ay, color=COLORS[e], label=LABELS[e])
        ax.plot(cx[-1], ay[-1], "o", color=COLORS[e], markersize=8, markeredgecolor="white",
                markeredgewidth=2)
    ax.set_xlabel("cumulative emissions (g CO₂)")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("Accuracy per gram of CO₂ (up and to the left is better)")
    ax.legend(fontsize=9, loc="lower right")
    save(fig, out, "acc_vs_co2")


def plot_ablation(summary, out):
    s = summary[summary["experiment"] != "E1_fedavg"].copy()
    s = s.iloc[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    specs = [("co2_change_pct", "CO₂ vs FedAvg (%)"), ("mb_change_pct", "Communication vs FedAvg (%)"),
             ("acc_change_pts", "Accuracy vs FedAvg (points)")]
    for ax, (col, title) in zip(axes, specs):
        vals = s[col].to_numpy()
        ax.barh(range(len(s)), vals, color=[COLORS[e] for e in s["experiment"]], height=0.6)
        ax.axvline(0, color=INK2, linewidth=1)
        for i, v in enumerate(vals):
            ax.annotate(f"{v:+.1f}", (v, i), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                        ha="left" if v >= 0 else "right", va="center", fontsize=9, color=INK)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        lo, hi = min(vals.min(), 0), max(vals.max(), 0)
        pad = 0.25 * (hi - lo + 1e-9)
        ax.set_xlim(lo - pad, hi + pad)
    axes[0].set_yticks(range(len(s)))
    axes[0].set_yticklabels(s["label"])
    fig.suptitle("Ablation: what each component contributes (mean over seeds)", y=1.02,
                 fontweight="bold")
    save(fig, out, "ablation")


def plot_energy_breakdown(summary, out):
    s = summary.copy()
    fig, ax = plt.subplots(figsize=(9, 4.4))
    y = np.arange(len(s))[::-1]
    ax.barh(y, s["compute_kwh_mean"] * 1000, color="#2a78d6", height=0.6, label="compute")
    ax.barh(y, s["comm_kwh_mean"] * 1000, left=s["compute_kwh_mean"] * 1000, color="#eb6834",
            height=0.6, label="communication", edgecolor="white", linewidth=2)
    ax.set_yticks(y)
    ax.set_yticklabels(s["label"])
    ax.set_xlabel("energy (Wh)")
    ax.set_title("Energy breakdown: compute vs communication")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    save(fig, out, "energy_breakdown")


def plot_participation(sub, out):
    exps = [e for e in ["E1_fedavg", "E2_greedy", "E6_full_fuzzy"]
            if (ROOT / "results" / sub / f"{e}_s0" / "metrics.json").exists()]
    if not exps:
        return
    fig, axes = plt.subplots(len(exps), 1, figsize=(10, 2.3 * len(exps)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, e in zip(axes, exps):
        m = json.loads((ROOT / "results" / sub / f"{e}_s0" / "metrics.json").read_text())
        part = np.array(m["participation"])
        regs = [c["region"] for c in m["clients"]]
        ax.bar(range(len(part)), part, color=[REGION_COLORS[r] for r in regs], width=0.75)
        ax.set_title(f"{LABELS[e]}  (Jain fairness = {m['jain_index']:.2f})", fontsize=11, loc="left")
        ax.set_ylabel("rounds")
        ax.grid(axis="x", visible=False)
    axes[-1].set_xlabel("client id")
    axes[-1].set_xticks(range(len(part)))
    handles = [plt.Rectangle((0, 0), 1, 1, color=REGION_COLORS[r]) for r in REGION_NAMES]
    fig.legend(handles, REGION_NAMES.values(), ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("How often each client was selected (seed 0), coloured by grid region",
                 fontweight="bold", y=1.0)
    save(fig, out, "participation")


def plot_fuzzy(out):
    pal = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
    panels = [(STAGE1_SETS, "carbon"), (STAGE1_SETS, "energy"), (STAGE1_SETS, "greenness"),
              (STAGE2_SETS, "staleness"), (STAGE2_SETS, "priority")]
    fig, axes = plt.subplots(1, 5, figsize=(21, 3.4))
    for ax, (sets, var) in zip(axes, panels):
        lo, hi = sets[var]["universe"]
        x = np.linspace(lo, hi, 400)
        for (t, spec), c in zip(sets[var]["terms"].items(), pal):
            ax.plot(x, mf(x, spec), color=c, label=t.replace("_", " "))
        ax.set_title(sets[var]["label"].split(" (")[0], fontsize=11)
        ax.set_ylim(-0.03, 1.08)
        ax.legend(fontsize=8, loc="center right")
    axes[0].set_ylabel("membership μ")
    fig.suptitle("Hierarchical fuzzy scheduler: membership functions "
                 "(stage 1: carbon, energy → greenness; stage 2: greenness, staleness → priority)",
                 fontweight="bold", y=1.05)
    save(fig, out, "fuzzy_membership")

    fis = GreenFuzzySystem()
    cs, ss = np.linspace(0, 600, 61), np.linspace(0, 20, 41)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, e in zip(axes, [0.1, 0.9]):
        Z = np.array([[fis.infer(c, e, s).priority for c in cs] for s in ss])
        im = ax.imshow(Z, origin="lower", aspect="auto", extent=[0, 600, 0, 20], cmap="Blues", vmin=0, vmax=1)
        ax.set_xlabel("carbon intensity (gCO₂/kWh)")
        ax.set_ylabel("staleness (rounds since selected)")
        ax.set_title(f"efficient device (energy = {e})" if e < 0.5 else f"power-hungry device (energy = {e})",
                     fontsize=11)
        ax.grid(False)
    fig.colorbar(im, ax=axes, label="selection priority")
    fig.suptitle("Fuzzy control surface: priority rises with cleaner grids AND with waiting time",
                 fontweight="bold", y=1.02)
    save(fig, out, "fuzzy_surface")


TUNING_GROUPS = [  # (label, colour, prefix, ordered names, short labels, chosen)
    ("Greedy (max staleness / cooldown)", COLORS["E2_greedy"],
     ["greedy_ms10_cd0", "greedy_ms10_cd1", "greedy_ms10_cd2", "greedy_ms10_cd3"],
     ["cd 0", "cd 1", "cd 2", "cd 3"], "greedy_ms10_cd1"),
    ("Fuzzy (staleness scale)", COLORS["E7_fuzzy"],
     ["fuzzy_ss2.0", "fuzzy_ss1.5", "fuzzy_ss1.0", "fuzzy_ss0.75"],
     ["×2.0", "×1.5", "×1.0", "×0.75"], "fuzzy_ss1.0"),
    ("Energy-adaptive aggregation (g_min)", COLORS["E8_ea_only"],
     ["ea_gmin0.3_b0.5_wl1", "ea_gmin0.5_b0.5_wl1", "ea_gmin0.7_b0.5_wl1"],
     ["0.3", "0.5", "0.7"], "ea_gmin0.7_b0.5_wl1"),
]


def plot_tuning(out):
    path = ROOT / "results" / "tuning" / "tuning.csv"
    if not path.exists():
        return
    t = pd.read_csv(path).set_index("name")
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.axhline(0, color="#b5b4ae", lw=1)
    ax.axvline(0, color="#b5b4ae", lw=1)
    ax.scatter([0], [0], s=90, color=COLORS["E1_fedavg"], zorder=5, edgecolor="white", linewidth=2,
               label="FedAvg (reference)")
    for label, col, names, short, chosen in TUNING_GROUPS:
        names = [n for n in names if n in t.index]
        x, y = t.loc[names, "co2_change_pct"], t.loc[names, "acc_change_pts"]
        ax.plot(x, y, "-o", color=col, ms=8, mec="white", mew=2, label=label, zorder=4)
        left = col == COLORS["E7_fuzzy"]
        for n, s, xi, yi in zip(names, short, x, y):
            ax.annotate(s, (xi, yi), textcoords="offset points", xytext=(-14 if left else 14, 4),
                        ha="right" if left else "left", fontsize=9, color=INK2)
        if chosen in t.index:
            ax.scatter(t.loc[chosen, "co2_change_pct"], t.loc[chosen, "acc_change_pts"], s=320,
                       facecolor="none", edgecolor=INK, linewidth=1.5, zorder=6)
    ax.scatter([], [], s=160, facecolor="none", edgecolor=INK, linewidth=1.5, label="chosen default")
    ax.set_xlabel("CO₂ change vs FedAvg (%)   ← greener")
    ax.set_ylabel("validation accuracy change (points)")
    ax.set_title("Tuning on the validation split: CO₂ saved vs accuracy given up")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    save(fig, out, "tuning_tradeoff")


def plot_ga(out):
    """GA extension: convergence, every evaluated individual, and tuned vs hand-designed sets."""
    log = ROOT / "results" / "ga" / "evals.jsonl"
    summ = ROOT / "results" / "ga" / "ga_summary.json"
    if not (log.exists() and summ.exists()):
        return
    from agfdl.scheduling.fuzzy import ruspini_terms
    ev = [json.loads(l) for l in log.read_text().splitlines()]
    s = json.loads(summ.read_text())
    # (1) convergence + (2) all individuals
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.3))
    h = s["history"]
    g = [x["gen"] for x in h]
    a1.plot(g, [x["best"] for x in h], "-o", color="#0d6b4a", label="best in population")
    a1.plot(g, [x["mean"] for x in h], "-o", color="#a3a29c", label="population mean")
    hand_s10 = [x["fitness"] for x in ev if x["seed"] == 10 and x["genome"] == [100.0, 350.0, 0.25, 0.75, 1.0, 8.0]]
    if hand_s10:
        a1.axhline(hand_s10[0], color="#eb6834", ls="--", lw=1.5, label="hand-designed sets (same seed)")
    a1.set_xlabel("generation"); a1.set_ylabel("fitness (validation)")
    a1.set_title("GA convergence"); a1.set_xticks(g); a1.legend(fontsize=9, loc="lower right")
    e10 = [x for x in ev if x["seed"] == 10]
    a2.scatter([x["acc_drop_pts"] for x in e10], [x["co2_saving_pct"] for x in e10], s=36,
               color="#9fb3a8", edgecolor="white", linewidth=0.8, label="evaluated individuals (seed 10)", zorder=3)
    best = s["best"]
    a2.scatter([best["acc_drop_mean"]], [best["co2_saving_mean"]], s=140, marker="*", color="#0d6b4a",
               zorder=5, label="selected GA solution (2-seed mean)")
    hd = s["hand_designed_two_seeds"]
    a2.scatter([hd["acc_drop_mean"]], [hd["co2_saving_mean"]], s=90, marker="D", color="#eb6834",
               zorder=5, label="hand-designed (2-seed mean)")
    a2.axvline(1.0, color="#b5b4ae", ls=":", lw=1.2)
    a2.text(1.04, a2.get_ylim()[0] + 1, "1-point accuracy budget", fontsize=8, color=INK2, rotation=90, va="bottom")
    a2.set_xlabel("validation accuracy drop vs FedAvg (points)  → worse")
    a2.set_ylabel("CO₂ saving vs FedAvg (%)  ↑ better")
    a2.set_title("Every individual the GA evaluated")
    a2.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    save(fig, out, "ga_search")
    # (3) tuned vs hand-designed membership functions
    hand = {"carbon": [100, 350, 0, 600], "staleness": [1, 8, 0, 20]}
    tuned = best["params"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
    pal = ["#2a78d6", "#eda100", "#e34948"]
    for ax, var, title in [(axes[0], "carbon", "carbon intensity (gCO₂/kWh)"),
                           (axes[1], "staleness", "staleness (rounds waiting)")]:
        lo, hi = hand[var][2], hand[var][3]
        x = np.linspace(lo, hi, 400)
        names = ["low", "medium", "high"] if var == "carbon" else ["fresh", "waiting", "stale"]
        for (t, spec), c, nm in zip(ruspini_terms(*hand[var][:2], lo, hi).items(), pal, names):
            ax.plot(x, mf(x, spec), color=c, ls="--", lw=1.4, alpha=0.75)
        for (t, spec), c, nm in zip(ruspini_terms(*tuned[var], lo, hi).items(), pal, names):
            ax.plot(x, mf(x, spec), color=c, lw=2.2, label=nm)
        ax.set_title(title, fontsize=11); ax.set_ylim(-0.03, 1.08); ax.set_ylabel("membership")
        ax.legend(fontsize=8.5, loc="center right", title="GA-tuned (solid)", title_fontsize=8.5)
    axes[0].plot([], [], color=INK2, ls="--", label="hand-designed")
    fig.suptitle("Membership functions: GA-tuned (solid) vs hand-designed (dashed, same 2-breakpoint encoding)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    save(fig, out, "ga_membership")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "femnist"])
    args = ap.parse_args()
    sub = "quick" if args.quick else "runs"
    sfx = "_quick" if args.quick else ""
    if args.dataset == "femnist":
        sub, sfx = "femnist/" + sub, "_femnist" + sfx
    out = ROOT / "results" / ("plots" + sfx)
    out.mkdir(parents=True, exist_ok=True)
    if args.dataset == "cifar10":   # dataset-independent figures live with the CIFAR-10 set
        plot_carbon(out)
        plot_fuzzy(out)
        plot_tuning(out)
        plot_ga(out)
    curves = load_curves(sub)
    if curves:
        plot_curves(curves, out, "accuracy", "test accuracy (%)", "Test accuracy per round", "accuracy")
        plot_curves(curves, out, "cum_co2_g", "cumulative g CO₂", "Cumulative CO₂ emissions", "cum_co2")
        plot_curves(curves, out, "cum_mb", "cumulative MB transferred", "Cumulative communication",
                    "cum_mb", exps=["E1_fedavg", "E4_compression", "E5_full_greedy", "E6_full_fuzzy"])
        plot_curves(curves, out, "mean_ci_selected", "gCO₂/kWh",
                    "Average grid carbon intensity of selected clients", "ci_selected",
                    exps=["E1_fedavg", "E2_greedy", "E7_fuzzy"])
        plot_acc_vs_co2(curves, out)
        tdir = ROOT / "results" / ("tables" + sfx)
        if (tdir / "summary.csv").exists():
            summary = pd.read_csv(tdir / "summary.csv")
            summary["order"] = summary["experiment"].map({e: i for i, e in enumerate(ORDER)})
            summary = summary.sort_values("order")
            plot_ablation(summary, out)
            plot_energy_breakdown(summary, out)
        plot_participation(sub, out)
    print(f"plots written to {out}")


if __name__ == "__main__":
    main()
