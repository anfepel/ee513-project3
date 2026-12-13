"""PSNR, SSIM, CNR and the equivalent frame count."""
from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity


def psnr(x, ref, data_range=1.0, mask=None):
    d = (np.asarray(x, np.float64) - ref) ** 2
    mse = d[mask].mean() if mask is not None else d.mean()
    return float(10 * np.log10(data_range ** 2 / mse))


def ssim(x, ref, data_range=1.0, mask=None):
    s, smap = structural_similarity(np.asarray(x, np.float64), np.asarray(ref, np.float64), data_range=data_range,
                                    full=True)
    return float(smap[mask].mean()) if mask is not None else float(s)


def cnr(img, roi, bg):
    a, b = img[roi], img[bg]
    return float(abs(a.mean() - b.mean()) / np.sqrt(a.var() + b.var()))


def equivalent_frames(m, curve, target):
    m, curve = np.asarray(m, float), np.asarray(curve, float)
    if target <= curve[0]:
        return float(m[0]), "<"
    if target >= curve[-1]:
        return float(m[-1]), ">"
    i = int(np.searchsorted(curve, target))
    t = (target - curve[i - 1]) / (curve[i] - curve[i - 1])
    return float(np.exp(np.log(m[i - 1]) + t * (np.log(m[i]) - np.log(m[i - 1])))), ""


def mean_std(v):
    v = np.asarray(v, float)
    return [float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else None]
