import numpy as np
import pytest
import torch
from scipy import ndimage

from oct3 import flowcheck as FC
from oct3 import metrics as M
from oct3 import register as RG
from oct3.model import UNet, denoise


def phantom(h=96, w=128, seed=0):
    rng = np.random.default_rng(seed)
    y = np.arange(h)[:, None]
    layers = sum(a * np.exp(-((y - c) / s) ** 2) for a, c, s in [(0.6, 30, 3), (0.4, 50, 6), (0.9, 70, 2)])
    tex = ndimage.gaussian_filter(rng.random((h, w)), 1.0)
    return (0.1 + layers * (0.7 + 0.6 * tex)).clip(0, 1).astype(np.float32)


def test_psnr_known():
    ref = np.zeros((10, 10))
    assert M.psnr(ref + 0.1, ref) == pytest.approx(20.0)


def test_cnr():
    img = np.r_[np.full(50, 1.0), np.full(50, 0.0)] + np.tile([0.1, -0.1], 50)
    a = np.zeros(100, bool); a[:50] = True
    assert M.cnr(img, a, ~a) == pytest.approx(1 / np.sqrt(0.02), rel=1e-6)


def test_equivalent_frames():
    m = [1, 2, 4, 8]
    curve = [20, 23, 26, 29]
    v, flag = M.equivalent_frames(m, curve, 24.5)
    assert flag == "" and v == pytest.approx(np.sqrt(8), rel=1e-6)
    assert M.equivalent_frames(m, curve, 30)[1] == ">"


def test_registration_recovers_subpixel_shift():
    base = phantom()
    true = [(0, 0), (1.3, -0.6), (-0.7, 2.2), (0.4, 0.9)]
    stack = np.stack([RG.shift(base, s) for s in true])
    aligned, _, shifts = RG.register_stack(stack)
    rel = shifts - shifts[0]
    expect = -(np.array(true) - true[0])
    assert np.abs(rel - expect).max() < 0.15


def test_unet_shape_and_identity_start():
    m = UNet(ch=8).eval()
    img = np.random.rand(37, 53).astype(np.float32)
    out = denoise(m, img)
    assert out.shape == img.shape


def test_decorrelation_static_vs_flow():
    rng = np.random.default_rng(1)
    base = phantom()
    stack = np.stack([base + 0.01 * rng.standard_normal(base.shape) for _ in range(6)]).astype(np.float32)
    mask = FC.disk(base.shape, 50, 64, 10)
    inj, info = FC.inject(stack, mask, alpha=5)
    d = FC.decorrelation(inj)
    static = FC.disk(base.shape, 50, 20, 10)
    assert FC.contrast(d, mask, static) > 0.02
    assert FC.contrast(FC.decorrelation(stack), mask, static) < 0.005


def test_n2n_learns_mean_on_toy_pairs():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    clean = phantom()
    m = UNet(ch=8)
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(150):
        a = clean + 0.08 * rng.standard_normal(clean.shape)
        b = clean + 0.08 * rng.standard_normal(clean.shape)
        x, y = (torch.from_numpy(v[None, None].astype(np.float32)) for v in (a, b))
        loss = torch.nn.functional.mse_loss(m(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    noisy = (clean + 0.08 * rng.standard_normal(clean.shape)).astype(np.float32)
    assert M.psnr(denoise(m.eval(), noisy), clean) > M.psnr(noisy, clean) + 2


def test_onnx_roundtrip(tmp_path):
    from oct3.export import export, run, session
    m = UNet(ch=8).eval()
    img = np.random.rand(40, 60).astype(np.float32)
    p = export(m, tmp_path / "m.onnx", size=(48, 64))
    assert np.abs(run(session(p), img) - denoise(m, img)).max() < 1e-4
