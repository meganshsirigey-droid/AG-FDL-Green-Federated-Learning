"""Server-side aggregation and the energy-adaptive workload.

FedAvg (McMahan et al., 2017):
    w_global <- w_global + sum_i p_i * delta_i,   with p_i = n_i / sum_j n_j

Energy-adaptive aggregation (AG-FDL), in two coupled pieces:
  1. Green score. For each selected client i, with c_i its expected CO2 for a full update:
         g_i = clip( min_j c_j / c_i , g_min, 1 )
     The greenest selected client has g = 1. A client that is 3x dirtier has g = 1/3.
  2. Adaptive workload. Client i trains on a fraction g_i of its local epoch (it does
     fewer SGD steps), so dirty clients spend less energy.
  3. Weights. p_i is proportional to (samples actually processed)^a * g_i^b, normalized.
     With a = 1 and b = 0 this is exactly FedAvg weighted by work done.
     b > 0 additionally trusts green updates a bit more.
     Weights are clipped to [w_min_ratio, w_max_ratio] x the FedAvg weight for stability.
"""
from __future__ import annotations

import numpy as np
import torch


def green_scores(expected_co2: list[float], g_min: float) -> np.ndarray:
    c = np.asarray(expected_co2, dtype=float)
    c = np.maximum(c, 1e-12)
    return np.clip(c.min() / c, g_min, 1.0)


def fedavg_weights(num_samples: list[int]) -> np.ndarray:
    n = np.asarray(num_samples, dtype=float)
    return n / n.sum()


def energy_adaptive_weights(samples_processed: list[int], green: np.ndarray, a: float = 1.0,
                            b: float = 0.5, w_min_ratio: float = 0.25,
                            w_max_ratio: float = 4.0) -> np.ndarray:
    n = np.asarray(samples_processed, dtype=float)
    base = n / n.sum()
    raw = np.power(n, a) * np.power(np.asarray(green, dtype=float), b)
    w = raw / raw.sum()
    w = np.clip(w, base * w_min_ratio, base * w_max_ratio)
    return w / w.sum()


def aggregate(global_flat: torch.Tensor, deltas: list[torch.Tensor],
              weights: np.ndarray, server_lr: float = 1.0) -> torch.Tensor:
    """Return the new global model vector."""
    upd = torch.zeros_like(global_flat)
    for d, w in zip(deltas, weights):
        upd.add_(d, alpha=float(w))
    return global_flat + server_lr * upd
