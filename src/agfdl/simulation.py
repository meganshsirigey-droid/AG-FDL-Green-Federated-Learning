"""The AG-FDL federated-learning simulation (server loop).

One round:
  1. Advance simulated time by ``hours_per_round`` and read each client's grid carbon intensity.
  2. Estimate each client's CO2 for a full update right now (energy model x carbon).
  3. Scheduler picks K clients (random / greedy carbon-aware / fuzzy).
  4. [energy-adaptive] green score g_i, so dirty clients do only a fraction g_i of the work.
  5. Each selected client downloads the global model, trains locally, and uploads its
     (optionally compressed, with error feedback) update.
  6. Energy and CO2 are booked per client: compute + communication, at that client's carbon intensity.
  7. Server aggregates (FedAvg weights, or energy-adaptive weights) and evaluates on the test set.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import yaml

from .aggregation import aggregate, energy_adaptive_weights, fedavg_weights, green_scores
from .carbon import CarbonTraces, start_hour_for_seed
from .client import evaluate, local_train
from .compression import Compressor
from .data import load_cifar10, load_femnist, make_partitions, subsample
from .energy import EnergyModel, assign_profiles, build_device_profiles, tensor_mb
from .metrics import jain_index, rounds_to_target, value_at_first
from .model import build_model, get_flat_params, num_params
from .scheduling import SelectionContext, build_scheduler

_DATA_CACHE: dict = {}


def _git_hash(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def _get_data(data_dir: str, dataset: str = "cifar10", max_writers=None):
    key = (data_dir, dataset, max_writers)
    if key not in _DATA_CACHE:
        if dataset == "femnist":
            _DATA_CACHE[key] = load_femnist(data_dir, max_writers=max_writers)
        else:
            _DATA_CACHE[key] = load_cifar10(data_dir)
    return _DATA_CACHE[key]


def expected_upload_ratio(comp_cfg: dict) -> float:
    """Upload size as a fraction of the dense update (used by schedulers for estimates)."""
    m, r = comp_cfg.get("method", "none"), comp_cfg.get("topk_ratio", 0.1)
    return {"none": 1.0, "int8": 0.25, "topk": 2.0 * r, "topk_int8": 1.25 * r}[m]


def run_simulation(cfg: dict, seed: int, out_dir: str | Path | None = None,
                   callback: Callable[[dict], None] | None = None,
                   project_root: str | Path = ".", verbose: bool = True) -> dict:
    """Run one FL experiment and return its summary metrics."""
    root = Path(project_root)
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(cfg.get("num_threads", torch.get_num_threads()))

    # ---- data -------------------------------------------------------------------------
    dcfg = cfg["data"]
    dataset = dcfg.get("dataset", "cifar10")
    fl = cfg["fl"]
    if dataset == "femnist":
        # naturally federated: one client per writer; the partition comes with the data
        x_tr, y_tr, x_te, y_te, parts = _get_data(str(root / dcfg["dir"]), "femnist", dcfg.get("max_writers"))
        if dcfg.get("eval_split", "test") == "val":
            # tuning mode: evaluate on a held-out slice of the TRAINING data (test set untouched)
            g = np.random.default_rng(789)
            vi = np.sort(g.choice(len(y_tr), int(dcfg.get("val_size", 20000)), replace=False))
            x_te, y_te = x_tr[vi], y_tr[vi]
        fl = {**fl, "num_clients": len(parts)}
    else:
        x_tr, y_tr, x_te, y_te, parts = _load_cifar(root, dcfg, fl, seed)
    return _run(cfg, seed, out_dir, callback, root, verbose, t0, x_tr, y_tr, x_te, y_te, parts, fl, dataset)


def _load_cifar(root, dcfg, fl, seed):
    x_tr, y_tr, x_te, y_te = _get_data(str(root / dcfg["dir"]))
    x_tr, y_tr = subsample(x_tr, y_tr, dcfg.get("train_fraction", 1.0), seed=123)
    x_te, y_te = subsample(x_te, y_te, dcfg.get("test_fraction", 1.0), seed=456)
    if dcfg.get("eval_split", "test") == "val":
        # Tuning mode: hold out a validation set from the TRAINING data and evaluate on it,
        # so hyper-parameters are never chosen by looking at the test set.
        g = np.random.default_rng(789)
        perm = g.permutation(len(y_tr))
        nv = int(dcfg.get("val_size", 4000))
        vi, ti = np.sort(perm[:nv]), np.sort(perm[nv:])
        x_te, y_te = x_tr[vi], y_tr[vi]
        x_tr, y_tr = x_tr[ti], y_tr[ti]
    parts = make_partitions(y_tr.numpy(), {**dcfg, "num_clients": fl["num_clients"]}, seed)
    return x_tr, y_tr, x_te, y_te, parts


def _run(cfg, seed, out_dir, callback, root, verbose, t0, x_tr, y_tr, x_te, y_te, parts, fl, dataset):

    # ---- clients: region + device -----------------------------------------------------
    ccfg = cfg["carbon"]
    traces = CarbonTraces(root / ccfg["dir"], ccfg["regions"])
    devices = build_device_profiles(cfg["energy"])
    clients = assign_profiles(fl["num_clients"], ccfg["regions"], devices,
                              [len(p) for p in parts], seed)
    emodel = EnergyModel(cfg["energy"]["sec_per_sample_ref"], cfg["energy"]["comm_kwh_per_mb"])

    # ---- model ------------------------------------------------------------------------
    model = build_model(cfg["model"]["name"], dataset=dataset)
    global_flat = get_flat_params(model)
    P = num_params(model)
    dense_mb = tensor_mb(P)

    sched = build_scheduler(cfg["scheduler"])
    comp_cfg = cfg["compression"]
    comp = Compressor(comp_cfg.get("method", "none"), comp_cfg.get("topk_ratio", 0.1),
                      comp_cfg.get("error_feedback", True))
    agg_cfg = cfg["aggregation"]
    energy_adaptive = agg_cfg.get("name", "fedavg") == "energy_adaptive"
    exp_mb = dense_mb * (1.0 + expected_upload_ratio(comp_cfg))   # download + upload

    rounds, hpr = fl["rounds"], ccfg.get("hours_per_round", 1)
    start = start_hour_for_seed(seed, traces.n_hours, rounds, hpr)
    N, K = fl["num_clients"], fl["clients_per_round"]
    rng_sel = np.random.default_rng(1_000 + seed)
    # Cross-device setting: only a random subset of clients is online each round. The same
    # availability sequence (its own RNG) is used for every method, so comparisons are paired.
    n_avail = fl.get("available_per_round")
    rng_av = np.random.default_rng(5_000 + seed)
    # staleness = 1 + number of rounds the client was AVAILABLE but not selected since it last
    # trained. When every client is always available this equals "rounds since last selected".
    skips = np.zeros(N, dtype=int)
    participation = np.zeros(N, dtype=int)
    exp_kwh = np.array([emodel.expected_update_kwh(c, fl["local_epochs"], exp_mb) for c in clients])
    n_samples = np.array([c.num_samples for c in clients])
    regions_arr = np.array([c.region for c in clients])

    cum = {"kwh": 0.0, "co2": 0.0, "mb": 0.0, "compute_kwh": 0.0, "comm_kwh": 0.0}
    rows: list[dict] = []
    tcfg = cfg["train"]
    acc0, loss0 = evaluate(model, global_flat, x_te, y_te)

    if verbose:
        print(f"[{cfg.get('name', 'run')} seed={seed}] params={P:,} ({dense_mb:.2f} MB), "
              f"clients={N}, K={K}, rounds={rounds}, start={traces.timestamp(start)}  init acc={acc0:.2f}%")

    for r in range(rounds):
        hour = start + r * hpr
        ci = traces.intensity_by_client(regions_arr, hour) if hasattr(traces, "intensity_by_client") \
            else np.array([traces.intensity(c.region, hour) for c in clients])
        exp_co2 = ci * exp_kwh
        staleness = skips + 1
        if n_avail and n_avail < N:
            avail = np.sort(rng_av.choice(N, n_avail, replace=False))
            ctx = SelectionContext(r, K, ci[avail], exp_co2[avail], exp_kwh[avail], staleness[avail],
                                   n_samples[avail], rng_sel)
            selected = sorted(int(avail[i]) for i in sched.select(ctx))
            skips[avail] += 1
        else:
            ctx = SelectionContext(r, K, ci, exp_co2, exp_kwh, staleness, n_samples, rng_sel)
            selected = sched.select(ctx)
            skips += 1
        skips[selected] = 0

        if energy_adaptive:
            g = green_scores([exp_co2[i] for i in selected], agg_cfg.get("g_min", 0.3))
            work = g if agg_cfg.get("adaptive_workload", True) else np.ones(len(selected))
        else:
            g, work = np.ones(len(selected)), np.ones(len(selected))

        deltas, processed, losses = [], [], []
        r_kwh = r_co2 = r_mb = r_ck = r_mk = 0.0
        r_time = 0.0
        for j, cid in enumerate(selected):
            c = clients[cid]
            crng = np.random.default_rng([seed, r, cid])
            delta, n_proc, tl = local_train(
                model, global_flat, x_tr, y_tr, parts[cid], fl["local_epochs"], float(work[j]),
                tcfg["batch_size"], tcfg["lr"], tcfg.get("momentum", 0.0),
                tcfg.get("weight_decay", 0.0), crng)
            packed = comp.compress(cid, delta)
            mb = dense_mb + packed.num_bytes / 1e6              # download full model + upload
            rep = emodel.report(c.device, n_proc, mb, ci[cid])
            deltas.append(packed.tensor)
            processed.append(n_proc)
            losses.append(tl)
            r_kwh += rep.total_kwh; r_co2 += rep.co2_g; r_mb += mb
            r_ck += rep.compute_kwh; r_mk += rep.comm_kwh
            r_time = max(r_time, rep.compute_seconds)
            participation[cid] += 1

        if energy_adaptive:
            w = energy_adaptive_weights(processed, g, agg_cfg.get("a", 1.0), agg_cfg.get("b", 0.5),
                                        agg_cfg.get("w_min_ratio", 0.25), agg_cfg.get("w_max_ratio", 4.0))
        else:
            w = fedavg_weights(processed)
        global_flat = aggregate(global_flat, deltas, w, agg_cfg.get("server_lr", 1.0))

        cum["kwh"] += r_kwh; cum["co2"] += r_co2; cum["mb"] += r_mb
        cum["compute_kwh"] += r_ck; cum["comm_kwh"] += r_mk
        if (r + 1) % cfg.get("eval_every", 1) == 0 or r == rounds - 1:
            acc, loss = evaluate(model, global_flat, x_te, y_te)
        else:
            acc, loss = float("nan"), float("nan")

        row = {
            "round": r + 1, "hour": hour, "timestamp_utc": str(traces.timestamp(hour)),
            "accuracy": acc, "test_loss": loss, "train_loss": float(np.mean(losses)),
            "selected": " ".join(map(str, selected)),
            "selected_regions": " ".join(clients[i].region for i in selected),
            "selected_devices": " ".join(clients[i].device.name for i in selected),
            "work_fraction": " ".join(f"{x:.2f}" for x in work),
            "mean_ci_selected": float(np.mean(ci[selected])),
            "mean_ci_all": float(np.mean(ci)),
            "round_kwh": r_kwh, "round_co2_g": r_co2, "round_mb": r_mb,
            "round_compute_kwh": r_ck, "round_comm_kwh": r_mk, "round_time_s": r_time,
            "cum_kwh": cum["kwh"], "cum_co2_g": cum["co2"], "cum_mb": cum["mb"],
            "cum_compute_kwh": cum["compute_kwh"], "cum_comm_kwh": cum["comm_kwh"],
            "ci_by_client": " ".join(f"{v:.1f}" for v in ci) if N <= 200 else "",
        }
        rows.append(row)
        if callback:
            callback({**row, "clients": clients, "participation": participation.copy(),
                      "explain": sched.explain()})
        if verbose and ((r + 1) % max(1, rounds // 10) == 0 or r == rounds - 1):
            print(f"  round {r+1:3d}  acc={acc:6.2f}%  cumCO2={cum['co2']:8.2f} g  "
                  f"cumkWh={cum['kwh']:.4f}  cumMB={cum['mb']:8.1f}  meanCI(sel)={row['mean_ci_selected']:.0f}")

    df = pd.DataFrame(rows)
    accs = df["accuracy"].tolist()
    target = cfg.get("target_accuracy", 50.0)
    summary = {
        "name": cfg.get("name", "run"), "seed": seed,
        "final_accuracy": float(df["accuracy"].dropna().iloc[-1]),
        "best_accuracy": float(df["accuracy"].max()),
        "final_accuracy_last3": float(df["accuracy"].dropna().iloc[-3:].mean()),
        "total_kwh": cum["kwh"], "total_co2_g": cum["co2"], "total_mb": cum["mb"],
        "compute_kwh": cum["compute_kwh"], "comm_kwh": cum["comm_kwh"],
        "mean_ci_selected": float(df["mean_ci_selected"].mean()),
        "jain_index": jain_index(participation),
        "clients_never_selected": int((participation == 0).sum()),
        "target_accuracy": target,
        "rounds_to_target": rounds_to_target(accs, target),
        "co2_to_target_g": value_at_first(accs, df["cum_co2_g"].tolist(), target),
        "sim_time_s": float(df["round_time_s"].sum()),
        "num_params": P, "start_utc": str(traces.timestamp(start)),
        "wall_seconds": time.time() - t0, "git": _git_hash(root),
        "participation": participation.tolist(),
        "clients": [{"cid": c.cid, "region": c.region, "device": c.device.name,
                     "num_samples": c.num_samples} for c in clients],
    }
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "per_round.csv", index=False)
        with open(out / "metrics.json", "w") as f:
            json.dump(summary, f, indent=2)
        with open(out / "config.yaml", "w") as f:
            yaml.safe_dump({**cfg, "seed": seed}, f, sort_keys=False)
    if verbose:
        print(f"  done in {summary['wall_seconds']:.0f}s  final acc={summary['final_accuracy']:.2f}%  "
              f"CO2={summary['total_co2_g']:.2f} g  kWh={summary['total_kwh']:.4f}  MB={summary['total_mb']:.0f}  "
              f"Jain={summary['jain_index']:.3f}")
    return summary
