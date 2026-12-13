from __future__ import annotations

import numpy as np

if not hasattr(np, "trapz"):            
    np.trapz = np.trapezoid
import bm3d as _bm3d
from skimage.restoration import denoise_nl_means

from .metrics import psnr


def bm3d(img, sigma):
    return np.asarray(_bm3d.bm3d(np.asarray(img, np.float32), sigma_psd=float(sigma)), np.float32)


def bm3d_psd(img, scale):
    from .noise import psd
    img = np.asarray(img, np.float32)
    return np.asarray(_bm3d.bm3d(img, sigma_psd=psd(img.shape, scale=float(scale))), np.float32)


def nlm(img, h, patch=5, dist=6):
    return denoise_nl_means(np.asarray(img, np.float32), h=float(h), patch_size=patch, patch_distance=dist,
                            fast_mode=True).astype(np.float32)


METHODS = {"bm3d": bm3d, "nlm": nlm, "bm3d_psd": bm3d_psd}


def tune(method, grid, pairs, verbose=True):
    fn = METHODS[method]
    scores = {}
    for p in grid:
        scores[float(p)] = float(np.mean([psnr(fn(x, p), r) for x, r in pairs]))
        if verbose:
            print(f"{method} {p:.4f}: {scores[float(p)]:.3f} dB")
    best = max(scores, key=scores.get)
    return best, scores
