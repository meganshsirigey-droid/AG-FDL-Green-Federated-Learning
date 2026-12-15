"""Lightweight compression of client model *updates* (delta = local - global).

Methods (bytes sent for an update with n elements):
  none       dense float32                      -> 4n
  int8       block-wise 8-bit quantization      -> n + 4*ceil(n/block)   (~4x smaller)
  topk       keep the k largest |values|        -> 8k  (float32 value + int32 index)
  topk_int8  top-k, with the values in int8     -> 5k + 4

Error feedback (EF): whatever a client does not send this round is kept in a local
residual and added to its next update. Without EF, top-k permanently throws away small
coordinates, which hurts convergence. With EF, the information is only delayed.
(Seide et al. 2014; Stich et al. 2018; Karimireddy et al. 2019)

Only the upload is compressed. The server broadcasts the full float32 model, since
clients that were not selected recently need the complete model anyway.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class Compressed:
    """What the server reconstructs, plus how many bytes went over the network."""
    tensor: torch.Tensor
    num_bytes: int


def quantize_int8_blockwise(x: torch.Tensor, block: int = 2048) -> tuple[torch.Tensor, int]:
    """Symmetric 8-bit quantization, with one float32 scale per block.

    Returns (dequantized tensor, bytes).
    """
    n = x.numel()
    pad = (-n) % block
    xp = torch.cat([x, x.new_zeros(pad)]) if pad else x
    xb = xp.view(-1, block)
    scale = xb.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
    q = torch.round(xb / scale).clamp_(-127, 127)
    deq = (q * scale).view(-1)[:n]
    return deq, n + 4 * math.ceil(n / block)


def topk_sparsify(x: torch.Tensor, ratio: float) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return (sparse dense-shaped tensor, kept indices, k)."""
    n = x.numel()
    k = max(1, int(math.ceil(ratio * n)))
    _, idx = torch.topk(x.abs(), k, sorted=False)
    out = torch.zeros_like(x)
    out[idx] = x[idx]
    return out, idx, k


class Compressor:
    def __init__(self, method: str = "none", topk_ratio: float = 0.1,
                 error_feedback: bool = True, int8_block: int = 2048):
        if method not in {"none", "int8", "topk", "topk_int8"}:
            raise ValueError(f"unknown compression method {method}")
        self.method = method
        self.topk_ratio = topk_ratio
        self.error_feedback = error_feedback and method != "none"
        self.int8_block = int8_block
        self.residuals: dict[int, torch.Tensor] = {}

    def dense_bytes(self, n: int) -> int:
        return 4 * n

    def compress(self, cid: int, delta: torch.Tensor) -> Compressed:
        """Compress a 1-D update tensor for client ``cid``, applying error feedback."""
        x = delta
        if self.error_feedback and cid in self.residuals:
            x = delta + self.residuals[cid]

        if self.method == "none":
            sent, nbytes = x.clone(), self.dense_bytes(x.numel())
        elif self.method == "int8":
            sent, nbytes = quantize_int8_blockwise(x, self.int8_block)
        elif self.method == "topk":
            sent, _, k = topk_sparsify(x, self.topk_ratio)
            nbytes = 8 * k
        else:  # topk_int8
            sparse, idx, k = topk_sparsify(x, self.topk_ratio)
            vals = sparse[idx]
            scale = vals.abs().max().clamp_min(1e-12) / 127.0
            deq_vals = torch.round(vals / scale).clamp_(-127, 127) * scale
            sent = torch.zeros_like(x)
            sent[idx] = deq_vals
            nbytes = 5 * k + 4

        if self.error_feedback:
            self.residuals[cid] = (x - sent).detach()
        return Compressed(sent, int(nbytes))
