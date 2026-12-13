"""
Report figures. Copilot functions.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import flowcheck as FC
from . import register as RG
from .data import RES, ROOT, CFG, load_stacks
from .evaluate import duke_pairs, loo, methods, rois
from .prepare import read_gray, strips

FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "figure.dpi": 200})
LABEL = {"input": "one ART10 frame", "nlm": "non-local means", "bm3d": "BM3D (white)",
         "bm3d_psd": "BM3D (measured spectrum)", "n2n": "Noise2Noise U-Net"}


def show(ax, img, title, vmax=1.0):
    ax.imshow(img, cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
    ax.set_title(title)
    ax.axis("off")


def fig_target(loc="subject02/loc05", box=(320, 470, 140, 200)):
    d = ROOT / CFG["basel_dir"] / "raw" / loc
    frames = sorted(d.glob(f"{d.name}_*.bmp"))
    stack = np.stack([read_gray(f) for f in frames])
    aligned, miss, shifts = RG.register_stack(stack, np.stack([strips(s) for s in stack]))
    target = read_gray(d / "target.bmp")
    ours = np.where(miss[1:], np.nan, aligned[1:])
    ours = np.nanmean(ours, 0)
    y, x, h, w = box
    sl = np.s_[y:y + h, x:x + w]
    fig, ax = plt.subplots(1, 3, figsize=(6.0, 2.2))
    show(ax[0], stack[0][sl], f"frame 001 (shift {shifts[0][1]:+.1f} px)")
    show(ax[1], target[sl], "shipped pseudoART100 (all 10)")
    show(ax[2], ours[sl], "mean of frames 002-010, registered")
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "target.png", bbox_inches="tight")
    plt.close(fig)


def fig_methods(index=4, k=0):
    s = load_stacks("test")[index]
    x, ref, mask = loo(s["repeats"], k)
    ms = methods()
    outs = {n: fn(x) for n, fn in ms.items()}
    layer, bg = rois(ref)
    cols = np.flatnonzero(layer.any(0))
    c = int(np.median(cols))
    r = int(np.flatnonzero(layer[:, c])[0])
    crops = {"outer retina": np.s_[r - 70:r + 20, c - 60:c + 60],
             "vitreous": np.s_[max(r - 230, 0):max(r - 230, 0) + 90, c - 180:c - 60]}
    names = list(outs) + ["reference"]
    imgs = dict(outs, reference=ref)
    fig, ax = plt.subplots(1 + len(crops), len(names), figsize=(1.25 * len(names), 1.5 * (1 + len(crops))))
    for j, n in enumerate(names):
        show(ax[0, j], imgs[n], LABEL.get(n, "mean of the other 8 frames"))
        for i, (cn, sl) in enumerate(crops.items(), start=1):
            vmax = 0.35 if cn == "vitreous" else 1.0
            show(ax[i, j], imgs[n][sl], cn + (" (stretched)" if vmax < 1 else ""), vmax)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "methods.png", bbox_inches="tight")
    plt.close(fig)
    return {"location": s["id"], "frame": k, "crops": {n: [sl[0].start, sl[1].start] for n, sl in crops.items()}}


def fig_frames():
    d = json.loads((RES / "frames.json").read_text())
    locs = d["locations"].values()
    curve = np.array([v["curve_psnr_db"] for v in locs])
    m = np.arange(1, 6)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.errorbar(m, curve.mean(0), curve.std(0, ddof=1), marker="o", color="k", label="mean of m ART10 frames", capsize=2)
    for n, col in [("nlm", "C2"), ("bm3d", "C1"), ("n2n", "C0")]:
        if n in d["summary"]:
            p = np.array([v[n]["psnr_db"] for v in locs])
            ax.axhline(p.mean(), color=col, ls="--", label=f"{LABEL[n]} on one frame")
    ax.set_xticks(m)
    ax.set_xlabel("ART10 frames averaged (x 10 B-scans)")
    ax.set_ylabel("PSNR against frames 007-010 (dB)")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "frames.png")
    plt.close(fig)


def fig_flow(index=0, alpha=4.0, n_frames=4):
    s = load_stacks("test")[index]
    r = np.nan_to_num(s["repeats"][:n_frames].astype(np.float32))
    mean = r.mean(0)
    cy, cx = FC.site(mean, 0.3)
    vessel = FC.disk(mean.shape, cy, cx, 8)
    inj, _ = FC.inject(r, vessel, alpha=alpha, seed=0)
    ms = methods(spectrum=False)
    sl = np.s_[cy - 40:cy + 40, cx - 60:cx + 60]
    fig, ax = plt.subplots(2, len(ms), figsize=(7.2, 2.6))
    for j, (n, fn) in enumerate(ms.items()):
        den = np.stack([fn(f) for f in inj])
        show(ax[0, j], den[0][sl], LABEL[n])
        ax[1, j].imshow(FC.decorrelation(den)[sl], cmap="magma", vmin=0, vmax=0.3)
        ax[1, j].set_title("decorrelation")
        ax[1, j].axis("off")
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "flow.png", bbox_inches="tight")
    plt.close(fig)


def fig_duke(eye="1"):
    from .evaluate import load_n2n
    from . import baselines as B
    rows = json.loads((RES / "duke.json").read_text())["rows"]
    sigma = next(r["param"] for r in rows if r["eye"] == eye and r["method"] == "bm3d")
    for e, x, ref in duke_pairs():
        if e == eye:
            break
    outs = {"input": x, "bm3d": B.bm3d(x, sigma)}
    n2n = load_n2n()
    if n2n is not None:
        outs["n2n"] = n2n(x)
    names = {"input": "one Bioptigen frame", "bm3d": f"BM3D, sigma {sigma}",
             "n2n": "Noise2Noise (Basel-trained)"}
    fig, ax = plt.subplots(1, len(outs) + 1, figsize=(7.2, 1.7))
    for a, (n, y) in zip(ax, outs.items()):
        show(a, np.clip(y, 0, 1), names[n])
    show(ax[-1], ref, "Duke registered average")
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "duke.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_target()
    print(fig_methods())
    fig_frames()
    fig_flow()
    fig_duke()
    print("figures in", FIG)
