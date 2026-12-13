"""
Made to test out of device
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu

from . import baselines as B
from .data import CACHE, RES, ROOT, CFG, load_stacks
from .metrics import cnr, equivalent_frames, mean_std, psnr, ssim

warnings.filterwarnings("ignore", message="Mean of empty slice")
BASE = RES / "baselines.json"
SIGMA_GRID = [0.03, 0.045, 0.06, 0.075, 0.09, 0.12, 0.15, 0.2]
H_GRID = [0.03, 0.045, 0.06, 0.075, 0.09, 0.12, 0.15]
PSD_GRID = [0.1, 0.25, 0.5, 1.0, 2.0]    


def loo(stack, k, slack=2):
    r = stack.astype(np.float32)
    others = np.delete(r, k, 0)
    cnt = (~np.isnan(others)).sum(0)
    ref = np.nanmean(others, 0)
    mask = ~np.isnan(r[k]) & (cnt >= len(others) - slack)
    return np.nan_to_num(r[k], nan=0.0), np.nan_to_num(ref, nan=0.0), mask


def rois(ref, below=(2, 2), above=(70, 20)):
    sm = ndimage.gaussian_filter(ref, 3)
    t = threshold_otsu(sm)
    bright = ndimage.binary_opening(sm > t, np.ones((5, 5)))
    h, w = ref.shape
    layer, bg = np.zeros_like(bright), np.zeros_like(bright)
    rows = np.arange(h)
    for c in range(w):
        idx = np.flatnonzero(bright[:, c])
        if idx.size < 20:
            continue
        ilm = idx[0]
        if ilm - above[1] < 10:                 
            continue
        peak = ilm + int(np.argmax(sm[ilm:, c]))
        layer[max(peak - below[0], 0):peak + below[1] + 1, c] = True
        bg[max(ilm - above[0], 0):ilm - above[1], c] = True
    return layer, bg


def score(y, ref, mask, layer, bg):
    return {"psnr": psnr(y, ref, mask=mask), "ssim": ssim(y, ref, mask=mask), "cnr": cnr(y, layer & mask, bg & mask)}


def load_n2n(name="n2n_best.pt"):
    import torch
    from .model import UNet, denoise
    p = RES / name
    if not p.exists():
        return None
    ck = torch.load(p, map_location="cpu", weights_only=False)
    m = UNet(ch=ck["ch"])
    m.load_state_dict(ck["model"])
    m.eval()
    return lambda x: np.clip(denoise(m, x), 0, 1)


def methods(spectrum=True):
    b = json.loads(BASE.read_text())
    out = {"input": lambda x: x,
           "nlm": lambda x: np.clip(B.nlm(x, b["nlm"]["best"]), 0, 1),
           "bm3d": lambda x: np.clip(B.bm3d(x, b["bm3d"]["best"]), 0, 1)}
    if "bm3d_psd" in b and spectrum:
        out["bm3d_psd"] = lambda x: np.clip(B.bm3d_psd(x, b["bm3d_psd"]["best"]), 0, 1)
    n2n = load_n2n()
    if n2n is not None:
        out["n2n"] = n2n
    return out


def tune():
    val = load_stacks("val")
    pairs = []
    for s in val:
        x, ref, mask = loo(s["repeats"], 0)
        pairs.append((x, ref, mask))
    res = {}
    part = RES / "tune_scores.json"            
    done = json.loads(part.read_text()) if part.exists() else {}
    for name, grid in [("nlm", H_GRID), ("bm3d", SIGMA_GRID), ("bm3d_psd", PSD_GRID)]:
        fn = B.METHODS[name]
        scores = {}
        for p in grid:
            key = f"{name} {p}"
            if key not in done:
                done[key] = float(np.mean([psnr(np.clip(fn(x, p), 0, 1), r, mask=m) for x, r, m in pairs]))
                part.write_text(json.dumps(done, indent=1))
            scores[p] = done[key]
            print(f"{name} {p}: {scores[p]:.3f} dB", flush=True)
        best = max(scores, key=scores.get)
        res[name] = {"best": best, "val_psnr_db": scores, "n_val_pairs": len(pairs),
                     "note": "input frame 0 of each validation location against the mean of the other 8"}
    res["input_val_psnr_db"] = float(np.mean([psnr(x, r, mask=m) for x, r, m in pairs]))
    BASE.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def test(frames=None, out=RES / "test.json"):
    stacks = load_stacks("test")
    ms = methods()
    rows = []
    prev = json.loads(out.read_text())["rows"] if out.exists() else []
    done = {(r["id"], r["k"], r["method"]) for r in prev}
    rows.extend(prev)
    for s in stacks:
        r = s["repeats"]
        for k in (frames if frames is not None else range(len(r))):
            x, ref, mask = loo(r, k)
            layer, bg = rois(ref)
            for name, fn in ms.items():
                if (s["id"], k, name) in done:
                    continue
                t0 = time.perf_counter()
                y = fn(x)
                rows.append({"id": s["id"], "k": int(k), "method": name, "s": time.perf_counter() - t0,
                             **score(y, ref, mask, layer, bg), "ref": score(ref, ref, mask, layer, bg)["cnr"]})
            print(s["id"], k, {n: round(rr["psnr"], 2) for rr in rows[-len(ms):] for n in [rr["method"]]}, flush=True)
            out.write_text(json.dumps({"rows": rows}, indent=0))
    summarize(rows, out)


def summarize(rows, out):
    summ = {}
    for name in sorted({r["method"] for r in rows}):
        rr = [r for r in rows if r["method"] == name]
        by_loc = {}
        for r in rr:
            by_loc.setdefault(r["id"], []).append(r)
        loc_psnr = [np.mean([r["psnr"] for r in v]) for v in by_loc.values()]
        summ[name] = {"n_pairs": len(rr), "n_locations": len(by_loc),
                      "psnr_db": mean_std([r["psnr"] for r in rr]), "ssim": mean_std([r["ssim"] for r in rr]),
                      "cnr": mean_std([r["cnr"] for r in rr]), "psnr_db_over_locations": mean_std(loc_psnr),
                      "seconds_per_bscan": mean_std([r["s"] for r in rr])}
    summ["reference_cnr"] = mean_std([r["ref"] for r in rows if r["method"] == "input"])
    json.dump({"summary": summ, "rows": rows}, open(out, "w"), indent=0)
    print(json.dumps(summ, indent=1))


def frames():
    stacks = load_stacks("test")
    ms = methods(spectrum=False)
    res = {"definition": ("input: frame 0 (file 002); curve: mean of frames 0..m-1, m = 1..5 (files 002-006); "
                          "reference: mean of frames 5-8 (files 007-010), disjoint from every input. One frame is an "
                          "ART10 image, itself the average of 10 B-scans."), "locations": {}}
    for s in stacks:
        r = s["repeats"].astype(np.float32)
        ref = np.nanmean(r[5:], 0)
        mask = ~np.isnan(r[:5]).any(0) & ~np.isnan(r[5:]).any(0)
        a = np.nan_to_num(r[:5])
        m = np.arange(1, 6)
        mse = np.array([np.mean((a[:k].mean(0) - ref)[mask] ** 2) for k in m])
        A = np.c_[1 / m, np.ones(5)]
        (fa, fb), *_ = np.linalg.lstsq(A, mse, rcond=None)
        curve = 10 * np.log10(1 / mse)
        loc = {"curve_psnr_db": curve.round(3).tolist(), "fit_a": float(fa), "fit_b": float(fb)}
        for name, fn in ms.items():
            if name == "input":
                continue
            md = float(np.mean((fn(a[0]) - ref)[mask] ** 2))
            p = 10 * np.log10(1 / md)
            interp, flag = equivalent_frames(m, curve, p)
            fit = fa / (md - fb) if md > fb else float("inf")
            loc[name] = {"psnr_db": p, "equivalent_frames_interp": interp, "flag": flag, "equivalent_frames_fit": fit}
        res["locations"][s["id"]] = loc
        print(s["id"], {k: (round(v["equivalent_frames_fit"], 2) if isinstance(v, dict) else None)
                        for k, v in loc.items() if isinstance(v, dict)}, flush=True)
    res["summary"] = frames_summary(res["locations"], [n for n in ms if n != "input"])
    (RES / "frames.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["summary"], indent=1))


def frames_summary(locs, names):
    locs = list(locs.values())
    m = np.arange(1, 6)
    mse = np.mean([10 ** (-np.array(v["curve_psnr_db"]) / 10) for v in locs], 0)
    (fa, fb), *_ = np.linalg.lstsq(np.c_[1 / m, np.ones(5)], mse, rcond=None)
    out = {"pooled_curve_psnr_db": (10 * np.log10(1 / mse)).round(3).tolist(), "pooled_fit": [float(fa), float(fb)]}
    for name in names:
        fits = np.array([v[name]["equivalent_frames_fit"] for v in locs])
        md = float(np.mean([10 ** (-v[name]["psnr_db"] / 10) for v in locs]))
        pooled = fa / (md - fb) if md > fb else float("inf")
        out[name] = {"pooled_psnr_db": float(10 * np.log10(1 / md)),
                     "equivalent_art10_frames_pooled": float(pooled),
                     "equivalent_art10_frames_median": float(np.median(fits)),
                     "equivalent_art10_frames_quartiles": np.percentile(fits, [25, 75]).round(2).tolist(),
                     "n_locations_beyond_5_measured": int(sum(v[name]["flag"] == ">" for v in locs)),
                     "n_locations": len(locs)}
    return out


def duke_pairs():
    root = ROOT / CFG["duke_dir"] / "Sparsity_SDOCT_DATASET_2012"
    import imageio.v3 as iio
    for d in sorted(root.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 99):
        if not d.is_dir():
            continue
        raw = [p for p in d.glob("*Raw Image.tif")]
        avg = [p for p in d.glob("*Averaged Image.tif")]
        if raw and avg:
            yield d.name, iio.imread(raw[0]).astype(np.float32) / 255, iio.imread(avg[0]).astype(np.float32) / 255


DUKE_SIGMA = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
DUKE_H = [0.05, 0.1, 0.15, 0.2, 0.3]


def duke():
    grid_p = RES / "duke_grid.json"
    grid = json.loads(grid_p.read_text()) if grid_p.exists() else {}
    n2n = load_n2n()
    eyes = list(duke_pairs())
    for eye, x, ref in eyes:
        for name, ps in [("nlm", DUKE_H), ("bm3d", DUKE_SIGMA)]:
            for p in ps:
                key = f"{eye} {name} {p}"
                if key not in grid:
                    grid[key] = psnr(np.clip(B.METHODS[name](x, p), 0, 1), ref)
                    grid_p.write_text(json.dumps(grid, indent=0))
        print(eye, "grid done", flush=True)
    rows = []
    for eye, x, ref in eyes:
        mask = np.ones_like(x, bool)
        layer, bg = rois(ref)
        outs = {"input": x}
        chosen = {}
        for name, ps in [("nlm", DUKE_H), ("bm3d", DUKE_SIGMA)]:
            others = {p: np.mean([grid[f"{e} {name} {p}"] for e, _, _ in eyes if e != eye]) for p in ps}
            chosen[name] = max(others, key=others.get)
            outs[name] = B.METHODS[name](x, chosen[name])
        if n2n is not None:
            outs["n2n"] = n2n(x)
        for name, y in outs.items():
            rows.append({"eye": eye, "method": name, "param": chosen.get(name),
                         **score(np.clip(y, 0, 1), ref, mask, layer, bg)})
        print(eye, chosen, {r["method"]: round(r["psnr"], 2) for r in rows[-len(outs):]}, flush=True)
    summ = {name: {"psnr_db": mean_std([r["psnr"] for r in rows if r["method"] == name]),
                   "ssim": mean_std([r["ssim"] for r in rows if r["method"] == name]),
                   "cnr": mean_std([r["cnr"] for r in rows if r["method"] == name and np.isfinite(r["cnr"])])}
            for name in dict.fromkeys(r["method"] for r in rows)}
    summ["n_eyes"] = len(eyes)
    summ["params_chosen"] = {n: sorted({r["param"] for r in rows if r["method"] == n}) for n in ("nlm", "bm3d")}
    (RES / "duke.json").write_text(json.dumps({"summary": summ, "rows": rows}, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    {"tune": tune, "test": test, "frames": frames, "duke": duke}[sys.argv[1]]()
