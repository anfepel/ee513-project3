"""ONNX export, 8-bit weights, and latency per B-scan.

Run from the Project 3 folder:
    python -m oct3.export                 export results/n2n_best.pt to results/n2n.onnx and n2n_int8.onnx
    python -m oct3.export latency         time both models and BM3D on one test B-scan (10 runs after one warm-up)
"""
from __future__ import annotations

import json
import platform
import sys
import time

import numpy as np
import torch

from .data import RES, load_stacks
from .model import UNet, pad_to

ONNX, ONNX8 = RES / "n2n.onnx", RES / "n2n_int8.onnx"


def load_model(name="n2n_best.pt"):
    ck = torch.load(RES / name, map_location="cpu", weights_only=False)
    m = UNet(ch=ck["ch"])
    m.load_state_dict(ck["model"])
    return m.eval()


def export(model, path=ONNX, size=(496, 768)):
    x = torch.zeros(1, 1, *size)
    torch.onnx.export(model, x, str(path), input_names=["bscan"], output_names=["denoised"], opset_version=17,
                      dynamic_axes={"bscan": {2: "h", 3: "w"}, "denoised": {2: "h", 3: "w"}}, dynamo=False)
    return path


def quantize(src=ONNX, dst=ONNX8, calib=None):
    """Static 8-bit quantization (QDQ), calibrated on a few validation B-scans."""
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    class Reader(CalibrationDataReader):
        def __init__(self, imgs):
            self.it = iter([{"bscan": i} for i in imgs])

        def get_next(self):
            return next(self.it, None)

    imgs = [prep(i) for i in calib]
    quantize_static(str(src), str(dst), Reader(imgs), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True)
    return dst


def prep(img, m=8):
    x, _ = pad_to(torch.from_numpy(img[None, None].astype(np.float32)), m)
    return x.numpy()


def session(path, provider="CPUExecutionProvider"):
    import onnxruntime as ort
    return ort.InferenceSession(str(path), providers=[provider])


def run(sess, img):
    h, w = img.shape
    return sess.run(None, {"bscan": prep(img)})[0][0, 0, :h, :w]


def timeit(fn, n=10):
    fn()                                            # warm-up, discarded
    t = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); t.append(time.perf_counter() - t0)
    return [1000 * float(np.mean(t)), 1000 * float(np.std(t, ddof=1))]


def latency():
    import onnxruntime as ort
    from .baselines import bm3d
    img = np.nan_to_num(load_stacks("test")[0]["repeats"][0].astype(np.float32))
    best = json.loads((RES / "baselines.json").read_text())["bm3d"]["best"] if (RES / "baselines.json").exists() else 0.05
    out = {"bscan_px": list(img.shape), "hardware": f"{platform.machine()} {platform.processor()} {platform.platform()}",
           "runs": "10 after one warm-up, mean and std in ms"}
    for name, path in [("fp32", ONNX), ("int8", ONNX8)]:
        for prov in ["CPUExecutionProvider", "CoreMLExecutionProvider"]:
            if path.exists() and prov in ort.get_available_providers():
                try:
                    s = session(path, prov)
                    out[f"{name} | {prov}"] = timeit(lambda: run(s, img))
                except Exception as e:            # Core ML can refuse a model or a dynamic shape
                    out[f"{name} | {prov}"] = f"failed: {type(e).__name__}: {str(e)[:200]}"
    out["bm3d (cpu)"] = timeit(lambda: bm3d(img, best), n=10)
    (RES / "latency.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "latency":
        return latency()
    m = load_model()
    export(m)
    calib = [np.nan_to_num(s["repeats"][0].astype(np.float32)) for s in load_stacks("val")[:8]]
    quantize(calib=calib)
    img = calib[0]
    with torch.no_grad():
        ref = m(torch.from_numpy(prep(img)))[0, 0, :img.shape[0], :img.shape[1]].numpy()
    for p in (ONNX, ONNX8):
        d = np.abs(run(session(p), img) - ref).max()
        print(f"{p.name}: max |onnx - torch| = {d:.2e}")


if __name__ == "__main__":
    main()
