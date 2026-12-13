"""
Validation against a synthetic signal that is useful for medical imaging
"""
from __future__ import annotations

import zlib

import numpy as np
from scipy import ndimage


def decorrelation(stack, win=3, eps=1e-6):
    a, b = stack[:-1].astype(np.float64), stack[1:].astype(np.float64)
    num = ndimage.uniform_filter(a * b, size=(1, win, win))
    den = ndimage.uniform_filter(0.5 * (a * a + b * b), size=(1, win, win))
    return (1 - num / (den + eps)).mean(0).astype(np.float32)


def speckle_field(shape, grain, rng):
    z = rng.standard_normal(shape)
    z = ndimage.gaussian_filter(z, grain)
    return (z - z.mean()) / z.std()


def grain_size(stack):
    d = stack[0] - stack[1]
    d = d - d.mean()
    f = np.fft.ifft2(np.abs(np.fft.fft2(d)) ** 2).real
    f = np.fft.fftshift(f / f.flat[0])
    cy, cx = np.array(f.shape) // 2

    def width(profile):
        r = min(profile[1], 0.999)
        return 0.3 if r < 0.05 else float(max(np.sqrt(-1 / (4 * np.log(r))), 0.3))
    return width(f[cy:, cx]), width(f[cy, cx:])


def inject(stack, mask, alpha=3.0, seed=0, static_sigma=None):
    rng = np.random.default_rng(seed)
    mean = stack.mean(0)
    if static_sigma is None:
        static_sigma = float(np.std(stack[0] - stack[1]) / np.sqrt(2))
    g = grain_size(stack)
    out = stack.copy()
    for n in range(len(stack)):
        out[n][mask] = (mean + alpha * static_sigma * speckle_field(mean.shape, g, rng))[mask]
    return np.clip(out, 0, 1), {"static_sigma": static_sigma, "alpha": alpha, "grain_sigma_px": list(g)}


def contrast(dmap, mask, static):
    return float(dmap[mask].mean() - dmap[static].mean())


def disk(shape, cy, cx, r):
    y, x = np.ogrid[:shape[0], :shape[1]]
    return (y - cy) ** 2 + (x - cx) ** 2 <= r * r


def site(ref, col_frac, depth=18):
    from .evaluate import rois
    from skimage.filters import threshold_otsu
    sm = ndimage.gaussian_filter(ref, 3)
    bright = ndimage.binary_opening(sm > threshold_otsu(sm), np.ones((5, 5)))
    c = int(col_frac * ref.shape[1])
    ilm = int(np.flatnonzero(bright[:, c])[0])
    return ilm + depth, c


def run(n_frames=4, alphas=(4.0,), radius=8, col_frac=0.3):
    import json
    from .data import RES, load_stacks
    from .evaluate import methods
    ms = methods(spectrum=False)
    part = RES / "flow_rows.json"                  
    rows = [x for x in (json.loads(part.read_text()) if part.exists() else []) if x["alpha"] in alphas]
    done = {(x["id"], x["alpha"], x["method"]) for x in rows}
    for s in load_stacks("test"):
        r = np.nan_to_num(s["repeats"][:n_frames].astype(np.float32))
        mean = r.mean(0)
        cy, cx = site(mean, col_frac)
        vessel = disk(mean.shape, cy, cx, radius)
        ring = disk(mean.shape, cy, cx, 2.5 * radius) & ~disk(mean.shape, cy, cx, 1.5 * radius)
        for a in alphas:
            inj, info = inject(r, vessel, alpha=a, seed=zlib.crc32(s["id"].encode()))
            for name, fn in ms.items():
                if (s["id"], a, name) in done:
                    continue
                den = np.stack([fn(f) for f in inj])
                d = decorrelation(den)
                rows.append({"id": s["id"], "alpha": a, "method": name, "contrast": contrast(d, vessel, ring),
                             "vessel_mean": float(den[:, vessel].mean()), "true_mean": float(mean[vessel].mean()),
                             "vessel_std_across_repeats": float(den[:, vessel].std(0).mean()), **info})
            part.write_text(json.dumps(rows))
            print(s["id"], a, {x["method"]: round(x["contrast"], 4) for x in rows[-len(ms):]}, flush=True)
    summ = {}
    for a in alphas:
        raw = {x["id"]: x["contrast"] for x in rows if x["alpha"] == a and x["method"] == "input"}
        for name in ms:
            sel = [x for x in rows if x["alpha"] == a and x["method"] == name]
            surv = [x["contrast"] / raw[x["id"]] for x in sel]
            summ[f"alpha {a} | {name}"] = {"contrast": [float(np.mean([x["contrast"] for x in sel])),
                                                       float(np.std([x["contrast"] for x in sel], ddof=1))],
                                           "survival": [float(np.mean(surv)), float(np.std(surv, ddof=1))],
                                           "vessel_mean_bias": float(np.mean([x["vessel_mean"] - x["true_mean"] for x in sel]))}
    out = {"definition": ("decorrelation contrast = mean decorrelation in the synthetic vessel minus the mean in the ring "
                          "of static tissue around it; survival = denoised contrast / raw contrast, per location. "
                          f"{n_frames} frames per location, vessel radius {radius} px, 18 rows under the ILM."),
           "summary": summ, "rows": rows}
    (RES / "flow.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    run()
