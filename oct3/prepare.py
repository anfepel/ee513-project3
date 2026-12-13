from __future__ import annotations

import json
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from scipy import ndimage

from . import register as RG
from .data import CACHE, ROOT, CFG, save_stacks

SPLIT = {"subject01": "train", "subject02": "train", "subject03": "train", "subject04": "train",
         "subject05": "val", "subject06": "test"}


def read_gray(p):
    a = iio.imread(p)
    return (a[..., 0] if a.ndim == 3 else a).astype(np.float32) / 255


def strips(img, run=40):
    z = img == 0
    h = ndimage.binary_opening(z, np.ones((1, run), bool))
    v = ndimage.binary_opening(z, np.ones((run, 1), bool))
    return h | v


def locations(basel_dir):
    for subj in sorted(Path(basel_dir, "raw").iterdir()):
        for loc in sorted(p for p in subj.iterdir() if p.is_dir()):
            yield subj.name, loc


FIRST = 1 


def prepare_location(loc, first=FIRST):
    frames = sorted(loc.glob(f"{loc.name}_*.bmp"))[first:]
    stack = np.stack([read_gray(f) for f in frames])
    missing = np.stack([strips(s) for s in stack])
    aligned, miss, shifts = RG.register_stack(stack, missing)
    my, mx = RG.valid_margin(shifts)
    sl = np.s_[:, my:stack.shape[1] - my, mx:stack.shape[2] - mx]
    aligned, miss = aligned[sl], miss[sl]
    aligned = np.clip(aligned, 0, 1)
    aligned[miss] = np.nan
    info = {"shifts_px": np.round(shifts, 3).tolist(), "margin_px": [my, mx],
            "missing_fraction": [float(m.mean()) for m in miss],
            "loo_corr": np.round(RG.loo_correlation(np.nan_to_num(aligned, nan=0.0)), 4).tolist()}
    return aligned.astype(np.float16), info


def all10():
    log = {}
    for subj, loc in locations(ROOT / CFG["basel_dir"]):
        _, info = prepare_location(loc, first=0)
        log[f"{subj}/{loc.name}"] = info
    (CACHE / "prepare_all10.json").write_text(json.dumps({"locations": log}, indent=1))
    return log


def main():
    out = {k: [] for k in ("train", "val", "test")}
    log = {}
    for subj, loc in locations(ROOT / CFG["basel_dir"]):
        stack, info = prepare_location(loc)
        key = f"{subj}/{loc.name}"
        out[SPLIT[subj]].append({"id": key, "subject": subj, "repeats": stack})
        log[key] = info
        print(key, stack.shape, "max |shift|", np.abs(info["shifts_px"]).max(0), "missing",
              round(float(np.mean(info["missing_fraction"])), 4))
    for split, stacks in out.items():
        save_stacks(split, stacks)
    sh = np.array([s for v in log.values() for s in v["shifts_px"]])
    summary = {"n_locations": {k: len(v) for k, v in out.items()},
               "abs_shift_px_mean": np.abs(sh).mean(0).round(3).tolist(),
               "abs_shift_px_p95": np.percentile(np.abs(sh), 95, axis=0).round(3).tolist(),
               "abs_shift_px_max": np.abs(sh).max(0).round(3).tolist(),
               "frames_with_strips": int(sum(f > 0.001 for v in log.values() for f in v["missing_fraction"])),
               "missing_fraction_mean": float(np.mean([f for v in log.values() for f in v["missing_fraction"]])),
               "locations": log}
    (CACHE / "prepare.json").write_text(json.dumps(summary, indent=1))
    print({k: v for k, v in summary.items() if k != "locations"})


if __name__ == "__main__":
    main()
