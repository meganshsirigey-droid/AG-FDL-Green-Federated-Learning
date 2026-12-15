"""Dataset loading and federated partitioning.

* CIFAR-10 (from the standard python pickle batches), split across clients with a Dirichlet
  label skew.
* FEMNIST (LEAF; 814k handwritten characters from 3,597 writers, 62 classes). It is naturally
  federated: each writer is one client, and each writer's samples are split 90/10 into train/test.

The whole dataset is held in memory as normalized float tensors and is batched by
index, which is much faster than a DataLoader for small CNNs on CPU.
"""
from __future__ import annotations

import pickle
import tarfile
from pathlib import Path

import numpy as np
import torch

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
FEMNIST_MEAN, FEMNIST_STD = 0.0363, 0.1592   # after inverting to white strokes on black
CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")


def _find_batches_dir(data_dir: Path) -> Path:
    """Return the ``cifar-10-batches-py`` dir, extracting the tar.gz if needed."""
    d = data_dir / "cifar-10-batches-py"
    if d.exists():
        return d
    tar = data_dir / "cifar-10-python.tar.gz"
    if tar.exists():
        with tarfile.open(tar) as t:
            try:
                t.extractall(data_dir, filter="data")
            except TypeError:  # Python versions without extraction filters
                t.extractall(data_dir)
        return d
    try:  # fall back to torchvision's downloader
        from torchvision.datasets import CIFAR10
        CIFAR10(root=str(data_dir), train=True, download=True)
        return d
    except Exception as e:  # pragma: no cover
        raise FileNotFoundError(
            f"CIFAR-10 not found in {data_dir}. Put cifar-10-python.tar.gz there.") from e


def _load_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    x = d[b"data"].reshape(-1, 3, 32, 32)
    y = np.array(d[b"labels"], dtype=np.int64)
    return x, y


def load_cifar10(data_dir: str | Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (x_train, y_train, x_test, y_test) as normalized float32 / int64 tensors."""
    bdir = _find_batches_dir(Path(data_dir))
    xs, ys = zip(*[_load_batch(bdir / f"data_batch_{i}") for i in range(1, 6)])
    x_tr, y_tr = np.concatenate(xs), np.concatenate(ys)
    x_te, y_te = _load_batch(bdir / "test_batch")
    mean = torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD).view(1, 3, 1, 1)

    def norm(x: np.ndarray) -> torch.Tensor:
        return (torch.from_numpy(x).float().div_(255.0) - mean) / std

    return norm(x_tr), torch.from_numpy(y_tr), norm(x_te), torch.from_numpy(y_te)


def partition_iid(labels: np.ndarray, num_clients: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Shuffle and split indices into ``num_clients`` near-equal shards."""
    idx = rng.permutation(len(labels))
    return [np.sort(s) for s in np.array_split(idx, num_clients)]


def partition_dirichlet(labels: np.ndarray, num_clients: int, alpha: float,
                        rng: np.random.Generator, min_size: int = 10) -> list[np.ndarray]:
    """Label-skewed non-IID split (Hsu et al., 2019).

    For each class, the class's samples are divided among clients in proportions drawn
    from Dirichlet(alpha). Smaller alpha gives more skew (each client sees few classes).
    We resample until every client has at least ``min_size`` samples.
    """
    num_classes = int(labels.max()) + 1
    for _ in range(100):
        parts: list[list[int]] = [[] for _ in range(num_clients)]
        for c in range(num_classes):
            idx_c = rng.permutation(np.where(labels == c)[0])
            props = rng.dirichlet(alpha * np.ones(num_clients))
            cuts = (np.cumsum(props) * len(idx_c)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(idx_c, cuts)):
                parts[k].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.sort(np.array(p, dtype=np.int64)) for p in parts]
    raise RuntimeError("Could not create a Dirichlet partition with min_size samples per client")


def make_partitions(labels: np.ndarray, cfg: dict, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    n = cfg["num_clients"]
    if cfg.get("partition", "dirichlet") == "iid":
        return partition_iid(labels, n, rng)
    return partition_dirichlet(labels, n, cfg.get("dirichlet_alpha", 0.5), rng)


def subsample(x: torch.Tensor, y: torch.Tensor, fraction: float, seed: int):
    """Stratified-ish random subset, used by the quick/demo config."""
    if fraction >= 1.0:
        return x, y
    g = np.random.default_rng(seed)
    idx = np.sort(g.choice(len(y), int(len(y) * fraction), replace=False))
    return x[idx], y[idx]


def load_femnist(data_dir: str | Path, test_fraction: float = 0.1, max_writers: int | None = None):
    """Return (x_train, y_train, x_test, y_test, writer_partitions).

    Images stay uint8 [N, 1, 28, 28] (strokes = high values) to save memory; they are
    normalized per batch by ``prep_batch``. ``writer_partitions[k]`` holds the train indices of
    writer k. The per-writer train/test split is fixed (seed 0), as in LEAF.
    """
    d = np.load(Path(data_dir) / "femnist.npz")
    x = 255 - d["x"]                       # white background -> black background
    y, w = d["y"].astype(np.int64), d["writer"]
    n_writers = int(w.max()) + 1
    keep = np.arange(n_writers)
    if max_writers and max_writers < n_writers:
        keep = np.sort(np.random.default_rng(0).choice(n_writers, max_writers, replace=False))
    rng = np.random.default_rng(0)
    order = np.argsort(w, kind="stable")
    bounds = np.searchsorted(w[order], np.arange(n_writers + 1))
    tr_idx, te_idx, sizes = [], [], []
    for k in keep:
        idx = rng.permutation(order[bounds[k]:bounds[k + 1]])
        n_te = max(1, int(round(len(idx) * test_fraction)))
        te_idx.append(idx[:n_te])
        tr_idx.append(idx[n_te:])
        sizes.append(len(idx) - n_te)
    tr, te = np.concatenate(tr_idx), np.concatenate(te_idx)
    starts = np.concatenate([[0], np.cumsum(sizes)])
    parts = [np.arange(starts[i], starts[i + 1]) for i in range(len(keep))]
    xt = lambda a: torch.from_numpy(np.ascontiguousarray(x[a])).unsqueeze(1)
    return xt(tr), torch.from_numpy(y[tr]), xt(te), torch.from_numpy(y[te]), parts


def prep_batch(xb: torch.Tensor) -> torch.Tensor:
    """Images stored as uint8 (FEMNIST) are normalized here; float tensors pass through."""
    if xb.dtype == torch.uint8:
        return (xb.float().div_(255.0) - FEMNIST_MEAN) / FEMNIST_STD
    return xb
