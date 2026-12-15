"""Local training on one client: plain mini-batch SGD starting from the global model."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import prep_batch
from .model import get_flat_params, set_flat_params


def local_train(model: nn.Module, global_flat: torch.Tensor, x: torch.Tensor, y: torch.Tensor,
                indices: np.ndarray, epochs: float, work_fraction: float, batch_size: int,
                lr: float, momentum: float, weight_decay: float,
                rng: np.random.Generator) -> tuple[torch.Tensor, int, float]:
    """Train from ``global_flat`` on the client's data.

    ``epochs * work_fraction`` sets how much data is processed. For example 1.0 * 0.4
    means 40% of one local epoch; this is how the energy-adaptive workload makes dirty
    clients do less work.

    Returns (delta = local - global, samples_processed, mean training loss).
    """
    set_flat_params(model, global_flat)
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    n = len(indices)
    total = max(batch_size, int(round(n * epochs * work_fraction)))
    steps = max(1, math.ceil(total / batch_size))
    order = np.concatenate([rng.permutation(indices) for _ in range(math.ceil(total / n) + 1)])
    processed, losses = 0, []
    for s in range(steps):
        b = order[s * batch_size:(s + 1) * batch_size]
        if len(b) == 0:
            break
        bt = torch.from_numpy(b)
        out = model(prep_batch(x[bt]))
        loss = F.cross_entropy(out, y[bt])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        processed += len(b)
        losses.append(loss.item())
    delta = get_flat_params(model) - global_flat
    return delta, processed, float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def evaluate(model: nn.Module, flat: torch.Tensor, x: torch.Tensor, y: torch.Tensor,
             batch_size: int = 1000) -> tuple[float, float]:
    """Return (accuracy %, mean cross-entropy loss) on (x, y)."""
    set_flat_params(model, flat)
    model.eval()
    correct, loss_sum = 0, 0.0
    for i in range(0, len(y), batch_size):
        out = model(prep_batch(x[i:i + batch_size]))
        loss_sum += F.cross_entropy(out, y[i:i + batch_size], reduction="sum").item()
        correct += (out.argmax(1) == y[i:i + batch_size]).sum().item()
    return 100.0 * correct / len(y), loss_sum / len(y)
