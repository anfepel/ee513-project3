"""
Quick denoise folder with B Scans
Functions made here are a copy of author's own research.

    python -m oct3.tool INPUT_DIR OUTPUT_DIR [--model results/n2n.onnx] [--coreml]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np

EXT = {".png", ".tif", ".tiff", ".npy"}


def read(p):
    a = np.load(p) if p.suffix == ".npy" else iio.imread(p)
    if a.ndim == 3:
        a = a[..., :3].mean(-1) if a.shape[-1] in (3, 4) else a[0]
    if np.issubdtype(a.dtype, np.integer):
        a = a / np.iinfo(a.dtype).max
    return np.asarray(a, np.float32)


def main(argv=None):
    from .export import ONNX, run, session
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--model", default=str(ONNX))
    ap.add_argument("--coreml", action="store_true", help="use Core ML (Apple GPU / Neural Engine)")
    a = ap.parse_args(argv)
    src, dst = Path(a.input), Path(a.output)
    dst.mkdir(parents=True, exist_ok=True)
    sess = session(a.model, "CoreMLExecutionProvider" if a.coreml else "CPUExecutionProvider")
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in EXT)
    times = []
    for p in files:
        img = read(p)
        t0 = time.perf_counter()
        out = run(sess, img)
        times.append(time.perf_counter() - t0)
        iio.imwrite(dst / (p.stem + ".png"), (np.clip(out, 0, 1) * 65535 + 0.5).astype(np.uint16))
    if times:
        t = np.array(times[1:] or times) * 1000
        print(f"{len(files)} B-scans to {dst}; {t.mean():.0f} ± {t.std():.0f} ms each (first one excluded)")


if __name__ == "__main__":
    main()
