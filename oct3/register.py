"""
Registration for B Scans.
Previous code by author debugged using AI tools to accomodate for 8 bit images
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.registration import phase_cross_correlation


def shift(img, s):
    return np.fft.ifft2(ndimage.fourier_shift(np.fft.fft2(img), s)).real.astype(np.float32)


def shift_mask(mask, s):
    m = ndimage.shift(mask.astype(np.float32), s, order=1, mode="constant", cval=1.0) > 0.01
    return ndimage.binary_dilation(m)


def estimate(ref, img, upsample=20):
    s, err, _ = phase_cross_correlation(ref, img, upsample_factor=upsample, normalization=None)
    return np.asarray(s, float), float(err)


def register_stack(stack, missing=None, upsample=20, passes=2):
    stack = np.asarray(stack, np.float32)
    missing = np.zeros(stack.shape, bool) if missing is None else missing
    med = np.median(stack, axis=0)
    filled = np.where(missing, med, stack)
    template = med
    for _ in range(passes):
        shifts = np.array([estimate(template, s, upsample)[0] for s in filled])
        shifts -= np.median(shifts, axis=0)        
        aligned = np.stack([shift(s, d) for s, d in zip(filled, shifts)])
        template = aligned.mean(0)
    miss = np.stack([shift_mask(m, d) for m, d in zip(missing, shifts)])
    return aligned, miss, shifts


def loo_correlation(aligned):
    n = len(aligned)
    total = aligned.sum(0)
    out = []
    for k in range(n):
        ref = (total - aligned[k]) / (n - 1)
        out.append(float(np.corrcoef(aligned[k].ravel(), ref.ravel())[0, 1]))
    return np.array(out)


def valid_margin(shifts, pad=3):
    m = np.ceil(np.abs(shifts).max(0)).astype(int) + pad
    return int(m[0]), int(m[1])
