"""
Scripts to understand the noise in dataset
"""
from __future__ import annotations

import json

import numpy as np

from .data import RES, load_stacks

LAG = 16


def masked_acf(d, m, lag=LAG):
    h, w = d.shape
    H, W = h + lag, w + lag
    F = lambda a: np.fft.rfft2(a, (H, W))
    num = np.fft.irfft2(np.abs(F(d * m)) ** 2, (H, W))
    den = np.fft.irfft2(np.abs(F(m.astype(np.float64))) ** 2, (H, W))
    acf = np.fft.fftshift(num / np.maximum(den, 1))
    cy, cx = H // 2, W // 2
    return acf[cy - lag:cy + lag + 1, cx - lag:cx + lag + 1], den[0, 0]


def estimate(split="train"):
    acc, weight = 0, 0
    for s in load_stacks(split):
        r = s["repeats"].astype(np.float64)
        for i in range(len(r) - 1):
            m = ~np.isnan(r[i]) & ~np.isnan(r[i + 1])
            d = np.nan_to_num((r[i] - r[i + 1]) / np.sqrt(2))
            d = np.where(m, d - d[m].mean(), 0)
            a, n = masked_acf(d, m)
            acc, weight = acc + a * n, weight + n
    acf = acc / weight
    np.save(RES / "noise_acf.npy", acf)
    c = LAG
    info = {"split": split, "sigma": float(np.sqrt(acf[c, c])),
            "correlation_at_lag_1": {"axial (down)": float(acf[c + 1, c] / acf[c, c]),
                                     "lateral (across)": float(acf[c, c + 1] / acf[c, c])},
            "correlation_at_lag_2": {"axial (down)": float(acf[c + 2, c] / acf[c, c]),
                                     "lateral (across)": float(acf[c, c + 2] / acf[c, c])},
            "white_fraction": float(acf[c, c] ** 2 / np.sum(acf ** 2)),
            "sigma_by_brightness": by_brightness(split)}
    (RES / "noise.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))
    return acf


BINS = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]


def by_brightness(split="train", step=3):
    acc = np.zeros((len(BINS) - 1, 2))
    for s in load_stacks(split)[::step]:
        r = s["repeats"].astype(np.float64)
        ref = np.nanmean(r[2:], 0)
        d = (r[0] - r[1]) / np.sqrt(2)
        m = ~np.isnan(d) & ~np.isnan(ref)
        idx = np.digitize(ref[m], BINS) - 1
        np.add.at(acc, idx.clip(0, len(BINS) - 2), np.c_[np.ones(m.sum()), d[m] ** 2])
    return [{"brightness": [BINS[i], BINS[i + 1]], "n_pixels": int(n), "sigma": float(np.sqrt(v / n))}
            for i, (n, v) in enumerate(acc) if n]


def psd(shape, acf=None, scale=1.0):
    acf = np.load(RES / "noise_acf.npy") if acf is None else acf
    M, N = shape
    R = np.zeros((M, N))
    L = acf.shape[0] // 2
    for dy in range(-L, L + 1):
        for dx in range(-L, L + 1):
            R[dy % M, dx % N] = acf[dy + L, dx + L]
    P = np.real(np.fft.fft2(R))
    return np.maximum(P, 1e-3 * P.max()) * M * N * scale


if __name__ == "__main__":
    estimate()
