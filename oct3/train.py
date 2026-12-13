"""
Noise2Noise training

For running
    python -m oct3.train --steps 8000     

Added a good way to track your training
    curve.png         training loss
    step_NNNNN.png    B Scan validation
    latest.png        a copy of the newest step image
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import CACHE, RES, load_stacks
from .metrics import psnr
from .model import UNet, denoise, n_params


def device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Pairs:

    def __init__(self, stacks, crop=128, seed=0):
        self.stacks, self.crop = stacks, crop
        self.rng = np.random.default_rng(seed)

    def batch(self, n):
        xs, ys = [], []
        while len(xs) < n:
            r = self.stacks[self.rng.integers(len(self.stacks))]["repeats"]
            i, j = self.rng.choice(len(r), 2, replace=False)
            h, w = r.shape[1:]
            y0, x0 = self.rng.integers(h - self.crop + 1), self.rng.integers(w - self.crop + 1)
            a = r[i, y0:y0 + self.crop, x0:x0 + self.crop].astype(np.float32)
            b = r[j, y0:y0 + self.crop, x0:x0 + self.crop].astype(np.float32)
            if np.isnan(a).any() or np.isnan(b).any():      
                continue
            if self.rng.random() < 0.5:
                a, b = a[:, ::-1], b[:, ::-1]
            xs.append(a.copy()); ys.append(b.copy())
        return torch.from_numpy(np.stack(xs)[:, None]), torch.from_numpy(np.stack(ys)[:, None])


def validate(model, stacks, dev, n=16):
    from .evaluate import loo
    model.eval()
    vals = []
    for s in stacks[:n]:
        x, ref, mask = loo(s["repeats"], 0)
        vals.append(psnr(np.clip(denoise(model, x, dev), 0, 1), ref, mask=mask))
    model.train()
    return float(np.mean(vals))


PREVIEW = {"index": 3, "rows": (230, 420), "cols": (180, 560)}    


def preview(model, stacks, dev, step, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .evaluate import loo
    s = stacks[PREVIEW["index"] % len(stacks)]
    x, ref, mask = loo(s["repeats"], 0)
    model.eval()
    y = np.clip(denoise(model, x, dev), 0, 1)
    model.train()
    (r0, r1), (c0, c1) = PREVIEW["rows"], PREVIEW["cols"]
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.2), gridspec_kw={"height_ratios": [1, 1.3]})
    for j, (img, title) in enumerate([(x, f"input frame ({psnr(x, ref, mask=mask):.2f} dB)"),
                                      (y, f"network, step {step} ({psnr(y, ref, mask=mask):.2f} dB)"),
                                      (ref, "mean of the other 8 frames (reference)")]):
        ax[0, j].imshow(img, cmap="gray", vmin=0, vmax=1)
        ax[0, j].add_patch(plt.Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, ec="yellow", lw=0.8))
        ax[1, j].imshow(img[r0:r1, c0:c1], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax[0, j].set_title(f"{s['id']}: {title}", fontsize=8)
        for a in ax[:, j]:
            a.axis("off")
    fig.tight_layout(pad=0.4)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"step_{step:05d}.png", dpi=110)
    fig.savefig(out / "latest.png", dpi=110)
    plt.close(fig)


def curve(log, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    v = np.array(log["val"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].plot(v[:, 0], v[:, 1], "o-", ms=3)
    ax[0].set_yscale("log"); ax[0].set_xlabel("step"); ax[0].set_ylabel("training loss (MSE, mean since last check)")
    ax[1].plot(v[:, 0], v[:, 2], "o-", ms=3, label="network")
    base = RES / "baselines.json"
    if base.exists():
        b = json.loads(base.read_text())
        ax[1].axhline(b["input_val_psnr_db"], color="gray", ls=":", label="input frame")
        for name, col in [("nlm", "C2"), ("bm3d", "C1")]:
            ax[1].axhline(b[name]["val_psnr_db"][str(b[name]["best"])], color=col, ls="--", label=f"{name} (tuned)")
    ax[1].set_xlabel("step"); ax[1].set_ylabel("validation PSNR (dB)"); ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "curve.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ch", type=int, default=32)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--name", default="n2n")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=None, help="stop at the next checkpoint after this long")
    a = ap.parse_args(argv)

    dev = device()
    train, val = load_stacks("train"), load_stacks("val")
    model = UNet(ch=a.ch).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr / 50)
    last, best = RES / f"{a.name}_last.pt", RES / f"{a.name}_best.pt"
    log = {"args": vars(a), "device": dev, "parameters": n_params(model), "val": [], "best_val_db": -1.0, "step": 0}
    if last.exists() and not a.fresh:
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        log = ck["log"]
        print(f"resumed at step {log['step']}")
    data = Pairs(train, a.crop, seed=log["step"])
    print(f"{dev}, {n_params(model)} parameters, {len(train)} train / {len(val)} val locations")

    out = RES / "training"
    t0 = time.time()
    run_loss = []
    while log["step"] < a.steps:
        x, y = (t.to(dev) for t in data.batch(a.batch))
        loss = F.mse_loss(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        run_loss.append(float(loss))
        log["step"] += 1
        if log["step"] % a.val_every == 0 or log["step"] == a.steps:
            v = validate(model, val, dev)
            log["val"].append([log["step"], float(np.mean(run_loss)), v])
            run_loss = []
            preview(model, val, dev, log["step"], out)
            curve(log, out)
            (RES / f"{a.name}_train.json").write_text(json.dumps(log, indent=1))
            if v > log["best_val_db"]:
                log["best_val_db"] = v
                torch.save({"model": model.state_dict(), "ch": a.ch, "step": log["step"]}, best)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "log": log}, last)
            print(f"step {log['step']}: loss {log['val'][-1][1]:.5f}, val {v:.2f} dB, {time.time() - t0:.0f} s"
                  f"  -> {out / 'latest.png'}", flush=True)
            if a.max_minutes and time.time() - t0 > 60 * a.max_minutes:
                print("stopping here; run the same command again to continue")
                return
    (RES / f"{a.name}_train.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
