"""Convert the FEMNIST parquet (Hugging Face flwrlabs/femnist, from LEAF) into a compact .npz.

Input : data/femnist/train-00000-of-00001.parquet   (814,277 images, 3,597 writers, 62 classes)
Output: data/femnist/femnist.npz with
          x       uint8  (N, 28, 28)  grayscale images
          y       int16  (N,)         class 0..61 (digits, upper-case, lower-case)
          writer  int32  (N,)         writer index 0..W-1  (each writer = one FL client)
          writers str    (W,)         original writer ids

    python experiments/prepare_femnist.py
"""
from __future__ import annotations

import io
import time

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from _path import ROOT


def main() -> None:
    src = ROOT / "data" / "femnist" / "train-00000-of-00001.parquet"
    dst = ROOT / "data" / "femnist" / "femnist.npz"
    t0 = time.time()
    pf = pq.ParquetFile(src)
    n = pf.metadata.num_rows
    x = np.empty((n, 28, 28), dtype=np.uint8)
    y = np.empty(n, dtype=np.int16)
    wid: list[str] = []
    i = 0
    for b in pf.iter_batches(batch_size=20_000, columns=["image", "writer_id", "character"]):
        imgs = b.column("image").to_pylist()
        for im in imgs:
            x[i] = np.asarray(Image.open(io.BytesIO(im["bytes"])).convert("L"), dtype=np.uint8)
            i += 1
        y[i - len(imgs):i] = b.column("character").to_numpy()
        wid.extend(b.column("writer_id").to_pylist())
        print(f"  decoded {i:,}/{n:,}", flush=True)
    writers, writer = np.unique(np.array(wid), return_inverse=True)
    np.savez_compressed(dst, x=x, y=y, writer=writer.astype(np.int32), writers=writers)
    print(f"saved {dst} : {n:,} images, {len(writers):,} writers, {int(y.max()) + 1} classes "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
