"""AG-FDL live demo dashboard.

    streamlit run dashboard/app.py

Tabs:
  1. Results    - pre-computed experiment results (KPIs, curves, table)
  2. Live run   - run a small simulation live and watch which clients get picked and why
  3. Fuzzy      - interactive explainer for the fuzzy-logic scheduler
  4. Grid data  - the real carbon-intensity traces behind the simulation
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agfdl.carbon import CarbonTraces  # noqa: E402
from agfdl.config import load_config  # noqa: E402
from agfdl.scheduling.fuzzy import (STAGE1_RULES, STAGE2_RULES, STAGE2_SETS, GreenFuzzySystem,  # noqa: E402
                                   mf, rule_to_text)

st.set_page_config(page_title="AG-FDL: Carbon-Aware Federated Learning", page_icon="🌱", layout="wide")

LABELS = {
    "E1_fedavg": "FedAvg (baseline)", "E2_greedy": "+ Greedy carbon scheduling",
    "E7_fuzzy": "+ Fuzzy carbon scheduling", "E8_ea_only": "+ Energy-adaptive aggregation",
    "E4_compression": "+ Compression", "E3_greedy_ea": "Greedy + energy-adaptive",
    "E5_full_greedy": "AG-FDL full (greedy)", "E6_full_fuzzy": "AG-FDL full (fuzzy)",
    "E9_fuzzy_comp": "AG-FDL recommended (fuzzy + compression)",
}
COLORS = {
    "E1_fedavg": "#2a78d6", "E2_greedy": "#eb6834", "E7_fuzzy": "#1baf7a", "E8_ea_only": "#eda100",
    "E4_compression": "#e87ba4", "E3_greedy_ea": "#008300", "E5_full_greedy": "#6250d6",
    "E6_full_fuzzy": "#e34948", "E9_fuzzy_comp": "#52514e",
}
REGION_NAMES = {"california": "California", "france": "France", "great_britain": "Great Britain",
                "germany": "Germany"}
REGION_COLORS = {"california": "#eda100", "france": "#2a78d6", "great_britain": "#1baf7a",
                 "germany": "#52514e"}

st.markdown("""
<style>
  .block-container {padding-top: 1.6rem;}
  div[data-testid="stMetricValue"] {font-size: 2.1rem;}
  .big-title {font-size: 2.0rem; font-weight: 700; margin-bottom: 0;}
  .subtitle {color: #6b6a65; margin-top: 0;}
  .tile {border-radius: 10px; padding: 8px 4px; text-align: center; font-size: 0.85rem;
         line-height: 1.25; color: #0b0b0b;}
  .tile b {font-size: 1.0rem;}
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="big-title">🌱 AG-FDL: Adaptive Green Federated Deep Learning</p>',
            unsafe_allow_html=True)
st.markdown('<p class="subtitle">A carbon-aware framework for sustainable AI at the edge · '
            'CIFAR-10 · real 2020 grid carbon traces (CA, FR, GB, DE)</p>', unsafe_allow_html=True)


# ------------------------------------------------------------------------- helpers
@st.cache_data
def load_results():
    for sub, tab in [("runs", "tables"), ("quick", "tables_quick")]:
        d = ROOT / "results" / sub
        if any(d.glob("*/metrics.json")):
            curves = {}
            for p in sorted(d.glob("*/per_round.csv")):
                m = json.loads((p.parent / "metrics.json").read_text())
                curves.setdefault(m["name"], []).append(pd.read_csv(p))
            summary = None
            if (ROOT / "results" / tab / "summary.csv").exists():
                summary = pd.read_csv(ROOT / "results" / tab / "summary.csv")
            return sub, curves, summary
    return None, {}, None


@st.cache_resource
def load_traces():
    return CarbonTraces(ROOT / "data" / "carbon", list(REGION_NAMES))


def mean_curve(dfs, col):
    a = np.stack([d[col].to_numpy(dtype=float) for d in dfs])
    return a.mean(0), a.std(0)


def fig_layout(fig, title, xt, yt, h=360):
    fig.update_layout(title=title, xaxis_title=xt, yaxis_title=yt, height=h, template="plotly_white",
                      margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.25),
                      hovermode="x unified", font=dict(size=14))
    return fig


def ci_color(ci: float) -> str:
    """Light green (clean) to orange (dirty), with an explicit legend in the UI."""
    t = float(np.clip(ci / 500.0, 0, 1))
    stops = [(0.0, (198, 239, 206)), (0.35, (255, 235, 156)), (0.7, (255, 199, 140)), (1.0, (240, 128, 110))]
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if t <= b:
            f = (t - a) / (b - a)
            c = [int(ca[i] + f * (cb[i] - ca[i])) for i in range(3)]
            return f"rgb({c[0]},{c[1]},{c[2]})"
    return "rgb(240,128,110)"


tab1, tab2, tab3, tab4 = st.tabs(["📊 Results", "▶️ Live run", "🧠 Fuzzy scheduler", "🌍 Grid carbon data"])

# =========================================================================== RESULTS
with tab1:
    sub, curves, summary = load_results()
    if not curves:
        st.info("No results yet. Run `python experiments/run_all.py` (or `--quick`) first.")
    else:
        if sub == "quick":
            st.caption("Showing QUICK results (small demo-size runs).")
        if summary is not None and "E1_fedavg" in set(summary["experiment"]):
            s = summary.set_index("experiment")
            best = next((e for e in ["E9_fuzzy_comp", "E6_full_fuzzy"] if e in s.index), s.index[-1])
            b, f = s.loc["E1_fedavg"], s.loc[best]
            st.subheader(f"{LABELS[best]} vs FedAvg")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("CO₂ emissions", f"{f['total_co2_g_mean']:.1f} g",
                      f"{f['co2_change_pct']:+.1f}%", delta_color="inverse")
            c2.metric("Energy", f"{f['total_kwh_mean']*1000:.0f} Wh",
                      f"{f['kwh_change_pct']:+.1f}%", delta_color="inverse")
            c3.metric("Communication", f"{f['total_mb_mean']:.0f} MB",
                      f"{f['mb_change_pct']:+.1f}%", delta_color="inverse")
            c4.metric("Accuracy", f"{f['final_accuracy_last3_mean']:.1f}%",
                      f"{f['acc_change_pts']:+.1f} pts")
        choices = [e for e in LABELS if e in curves]
        default = [e for e in ["E1_fedavg", "E7_fuzzy", "E6_full_fuzzy", "E9_fuzzy_comp"] if e in curves]
        sel = st.multiselect("Experiments", choices, default=default, format_func=lambda e: LABELS[e])
        cA, cB = st.columns(2)
        for col, (ycol, title, yt) in zip([cA, cB], [("accuracy", "Test accuracy", "accuracy (%)"),
                                                     ("cum_co2_g", "Cumulative CO₂", "g CO₂")]):
            fig = go.Figure()
            for e in sel:
                x = curves[e][0]["round"]
                m, sd = mean_curve(curves[e], ycol)
                fig.add_trace(go.Scatter(x=x, y=m, name=LABELS[e], line=dict(color=COLORS[e], width=3)))
            col.plotly_chart(fig_layout(fig, title, "round (= simulated hour)", yt), width="stretch")
        cC, cD = st.columns(2)
        fig = go.Figure()
        for e in sel:
            cx, _ = mean_curve(curves[e], "cum_co2_g")
            ay, _ = mean_curve(curves[e], "accuracy")
            fig.add_trace(go.Scatter(x=cx, y=ay, name=LABELS[e], line=dict(color=COLORS[e], width=3)))
        cC.plotly_chart(fig_layout(fig, "Accuracy per gram of CO₂ (up-left is better)", "cumulative g CO₂",
                                   "accuracy (%)"), width="stretch")
        fig = go.Figure()
        for e in sel:
            m, _ = mean_curve(curves[e], "cum_mb")
            fig.add_trace(go.Scatter(x=curves[e][0]["round"], y=m, name=LABELS[e],
                                     line=dict(color=COLORS[e], width=3)))
        cD.plotly_chart(fig_layout(fig, "Cumulative communication", "round", "MB"), width="stretch")
        if summary is not None:
            st.subheader("All experiments (mean over seeds)")
            t = summary[["label", "final_accuracy_last3_mean", "acc_change_pts", "total_co2_g_mean",
                         "co2_change_pct", "total_kwh_mean", "total_mb_mean", "mb_change_pct",
                         "mean_ci_selected_mean", "jain_index_mean"]].copy()
            t.columns = ["Experiment", "Accuracy %", "Δ acc (pts)", "CO₂ (g)", "Δ CO₂ %", "Energy (kWh)",
                         "Comm (MB)", "Δ MB %", "Avg grid gCO₂/kWh", "Jain fairness"]
            st.dataframe(t.style.format({"Accuracy %": "{:.2f}", "Δ acc (pts)": "{:+.2f}", "CO₂ (g)": "{:.2f}",
                                         "Δ CO₂ %": "{:+.1f}", "Energy (kWh)": "{:.4f}", "Comm (MB)": "{:.0f}",
                                         "Δ MB %": "{:+.1f}", "Avg grid gCO₂/kWh": "{:.0f}",
                                         "Jain fairness": "{:.3f}"}),
                         width="stretch", hide_index=True)

# ========================================================================== LIVE RUN
with tab2:
    st.markdown("Run a **small live simulation** (12 clients, 4 per round, 30% of CIFAR-10). "
                "Each round is one simulated hour on the real 2020 grid traces.")
    c1, c2, c3, c4 = st.columns(4)
    sched = c1.selectbox("Scheduler", ["fuzzy", "greedy", "random"],
                         format_func={"fuzzy": "Fuzzy logic (AG-FDL)", "greedy": "Greedy carbon-aware",
                                      "random": "Random (FedAvg)"}.get)
    agg = c2.selectbox("Aggregation", ["fedavg", "energy_adaptive"],
                       format_func={"energy_adaptive": "Energy-adaptive", "fedavg": "FedAvg"}.get)
    comp = c3.selectbox("Compression", ["topk_int8", "int8", "topk", "none"],
                        format_func={"topk_int8": "Top-10% + int8", "int8": "int8 only", "topk": "Top-10%",
                                     "none": "None"}.get)
    rounds = c4.slider("Rounds", 6, 24, 16)
    go_btn = st.button("▶ Run live simulation", type="primary")

    ref_dir = ROOT / "results" / "quick" / "E1_fedavg_s0"
    ref = pd.read_csv(ref_dir / "per_round.csv") if (ref_dir / "per_round.csv").exists() else None

    hdr = st.empty()
    grid_ph = st.empty()
    st.caption("Tile colour = the client's grid carbon intensity right now (green = clean, orange/red = dirty). "
               "**Bold border + ✅ = selected this round.** Number = work fraction (energy-adaptive).")
    cL, cR = st.columns(2)
    acc_ph, co2_ph = cL.empty(), cR.empty()
    log_ph = st.empty()

    def render(rows, clients, latest):
        r = latest
        hdr.markdown(f"### Round {r['round']} · {pd.Timestamp(r['timestamp_utc']).strftime('%b %d, %H:00 UTC')} · "
                     f"accuracy **{r['accuracy']:.1f}%** · cumulative CO₂ **{r['cum_co2_g']:.2f} g**")
        sel = set(map(int, r["selected"].split()))
        work = dict(zip(map(int, r["selected"].split()), r["work_fraction"].split()))
        cis = list(map(float, r["ci_by_client"].split()))
        prio = r.get("explain", {}).get("priority")
        html = '<div style="display:grid;grid-template-columns:repeat(6,1fr);gap:8px;">'
        for c in clients:
            ci = cis[c.cid]
            on = c.cid in sel
            border = "3px solid #0b0b0b" if on else "1px solid #d5d4cf"
            extra = f"<br>work {work[c.cid]}" if on else ""
            pr = f"<br>priority {prio[c.cid]:.2f}" if prio else ""
            html += (f'<div class="tile" style="background:{ci_color(ci)};border:{border};">'
                     f'{"✅ " if on else ""}<b>Client {c.cid}</b><br>{REGION_NAMES[c.region]}<br>'
                     f'{c.device.name.replace("_", " ")}<br><b>{ci:.0f}</b> gCO₂/kWh{pr}{extra}</div>')
        html += "</div>"
        grid_ph.markdown(html, unsafe_allow_html=True)
        df = pd.DataFrame(rows)
        fa = go.Figure()
        fc = go.Figure()
        if ref is not None:
            rr = ref[ref["round"] <= rounds]
            fa.add_trace(go.Scatter(x=rr["round"], y=rr["accuracy"], name="FedAvg reference",
                                    line=dict(color="#2a78d6", width=2, dash="dot")))
            fc.add_trace(go.Scatter(x=rr["round"], y=rr["cum_co2_g"], name="FedAvg reference",
                                    line=dict(color="#2a78d6", width=2, dash="dot")))
        fa.add_trace(go.Scatter(x=df["round"], y=df["accuracy"], name="This run",
                                line=dict(color="#e34948", width=3)))
        fc.add_trace(go.Scatter(x=df["round"], y=df["cum_co2_g"], name="This run",
                                line=dict(color="#e34948", width=3)))
        acc_ph.plotly_chart(fig_layout(fa, "Test accuracy", "round", "accuracy (%)", 320),
                            width="stretch", key=f"a{r['round']}")
        co2_ph.plotly_chart(fig_layout(fc, "Cumulative CO₂", "round", "g CO₂", 320),
                            width="stretch", key=f"c{r['round']}")

    if go_btn:
        try:
            from agfdl.simulation import run_simulation
            cfg = load_config(ROOT / "configs" / "base.yaml", ROOT / "configs" / "quick.yaml")
            cfg["name"] = "live_demo"
            cfg["fl"]["rounds"] = rounds
            cfg["scheduler"]["name"] = sched
            cfg["aggregation"]["name"] = agg
            cfg["compression"]["method"] = comp
            rows: list[dict] = []

            def cb(rec):
                row = {k: v for k, v in rec.items() if k not in ("clients", "participation")}
                rows.append(row)
                render(rows, rec["clients"], row)

            with st.spinner("Training..."):
                summ = run_simulation(copy.deepcopy(cfg), seed=0, callback=cb, project_root=ROOT, verbose=False)
            msg = f"Done: final accuracy {summ['final_accuracy']:.1f}%, CO₂ {summ['total_co2_g']:.2f} g"
            if ref is not None:
                rr = ref[ref["round"] <= rounds].iloc[-1]
                msg += (f" (FedAvg reference: {rr['accuracy']:.1f}%, {rr['cum_co2_g']:.2f} g → "
                        f"{100*(summ['total_co2_g']/rr['cum_co2_g']-1):+.0f}% CO₂)")
            st.success(msg)
        except Exception as e:  # never crash during the demo
            st.error(f"Live run failed ({e}). Showing a cached run instead.")
            cached = ROOT / "results" / "quick" / "E9_fuzzy_comp_s0" / "per_round.csv"
            if cached.exists():
                st.line_chart(pd.read_csv(cached).set_index("round")[["accuracy"]])

# ============================================================================ FUZZY
with tab3:
    st.markdown("The fuzzy scheduler is a **two-stage (hierarchical) Mamdani system** with 18 readable rules. "
                "**Stage 1** turns grid carbon + device energy into a *greenness* score. **Stage 2** combines "
                "greenness with *how long the client has waited* into a selection priority, so green clients "
                "rotate often and clients on dirty grids are not starved. Move the sliders.")
    fis = GreenFuzzySystem()
    c1, c2, c3 = st.columns(3)
    ci_v = c1.slider("Grid carbon intensity (gCO₂/kWh)", 0, 600, 180, 5)
    en_v = c2.slider("Device energy per update (0 = most efficient, 1 = least)", 0.0, 1.0, 0.4, 0.01)
    st_v = c3.slider("Staleness (rounds since last selected)", 0, 20, 3)
    res = fis.infer(ci_v, en_v, st_v)
    m1, m2, m3 = st.columns(3)
    m1.metric("Stage 1 → greenness", f"{res.greenness:.3f}")
    m2.metric("Stage 2 → selection priority", f"{res.priority:.3f}")
    verdict = ("very likely selected" if res.priority > 0.75 else "likely selected" if res.priority > 0.55
               else "maybe" if res.priority > 0.4 else "unlikely selected")
    m3.metric("Verdict", verdict)

    def fis_plot(stage, value, title, xlabel):
        fig = go.Figure()
        for t, spec in stage.sets[stage.output]["terms"].items():
            fig.add_trace(go.Scatter(x=stage.y, y=mf(stage.y, spec), name=t.replace("_", " "),
                                     line=dict(width=1, dash="dot")))
        fig.add_trace(go.Scatter(x=stage.y, y=agg_of(stage), name="aggregated output", fill="tozeroy",
                                 line=dict(color="#e34948", width=3)))
        fig.add_vline(x=value, line=dict(color="#0b0b0b", width=2), annotation_text=f"centroid = {value:.2f}")
        return fig_layout(fig, title, xlabel, "membership", 300)

    def agg_of(stage):
        return res.stage1.aggregated if stage is fis.stage1 else res.stage2.aggregated

    p1, p2 = st.columns(2)
    p1.plotly_chart(fis_plot(fis.stage1, res.greenness, "Stage 1 output: greenness", "greenness"), width="stretch")
    p2.plotly_chart(fis_plot(fis.stage2, res.priority, "Stage 2 output: priority", "priority"), width="stretch")
    r1, r2 = st.columns(2)
    for col, rules, r, outname, title in [(r1, STAGE1_RULES, res.stage1, "greenness", "Stage 1 rules"),
                                          (r2, STAGE2_RULES, res.stage2, "priority", "Stage 2 rules")]:
        df_r = pd.DataFrame({"Rule": [rule_to_text(x, outname) for x in rules], "Firing": r.firing})
        col.markdown(f"**{title}**")
        col.dataframe(df_r.style.bar(subset=["Firing"], vmin=0, vmax=1, color="#86b6ef")
                      .format({"Firing": "{:.2f}"}), width="stretch", hide_index=True)

# ============================================================================ GRID
with tab4:
    tr = load_traces()
    day = st.slider("Day of 2020", 0, 360, 160)
    hrs = np.arange(day * 24, day * 24 + 24 * 7)
    fig = go.Figure()
    for i, r in enumerate(tr.regions):
        fig.add_trace(go.Scatter(x=pd.to_datetime(tr.timestamps[hrs]), y=tr.matrix[i, hrs],
                                 name=REGION_NAMES[r], line=dict(color=REGION_COLORS[r], width=2.5)))
    st.plotly_chart(fig_layout(fig, "Grid carbon intensity, 7 days (UTC)", "time (UTC)", "gCO₂/kWh", 420),
                    width="stretch")
    st.dataframe(tr.stats().assign(region=lambda d: d["region"].map(REGION_NAMES)).round(1),
                 hide_index=True)
    st.caption("Source: Wiesner et al., 'Let's Wait Awhile', ACM Middleware 2021 (ENTSO-E and CAISO data), "
               "resampled to hourly UTC.")
