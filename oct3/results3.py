from __future__ import annotations

import json

import numpy as np

from .data import CACHE, RES, ROOT, load_stacks
from .metrics import mean_std, psnr


def paired(rows, a, b, key="psnr"):
    ia = {(r["id"], r["k"]): r[key] for r in rows if r["method"] == a}
    ib = {(r["id"], r["k"]): r[key] for r in rows if r["method"] == b}
    d = np.array([ia[k] - ib[k] for k in ia if k in ib])
    by_loc = {}
    for (loc, _), v in zip([k for k in ia if k in ib], d):
        by_loc.setdefault(loc, []).append(v)
    loc_means = np.array([np.mean(v) for v in by_loc.values()])
    return {"mean": float(d.mean()), "se_over_locations": float(loc_means.std(ddof=1) / np.sqrt(len(loc_means))),
            "pairs_a_better": int((d > 0).sum()), "n_pairs": int(d.size), "locations_a_better": int((loc_means > 0).sum()),
            "n_locations": len(loc_means)}


def int8_check():
    from .evaluate import loo
    from .export import ONNX, ONNX8, run, session
    s32, s8 = session(ONNX), session(ONNX8)
    out = {"fp32": [], "int8": [], "int8_vs_fp32": []}
    for s in load_stacks("test"):
        x, ref, mask = loo(s["repeats"], 0)
        a, b = np.clip(run(s32, x), 0, 1), np.clip(run(s8, x), 0, 1)
        out["fp32"].append(psnr(a, ref, mask=mask))
        out["int8"].append(psnr(b, ref, mask=mask))
        out["int8_vs_fp32"].append(psnr(b, a))
    d = np.array(out["int8"]) - np.array(out["fp32"])
    return {"psnr_fp32_db": mean_std(out["fp32"]), "psnr_int8_db": mean_std(out["int8"]),
            "int8_minus_fp32_db": mean_std(d), "int8_against_fp32_output_psnr_db": mean_std(out["int8_vs_fp32"]),
            "file_mb": {"fp32": ONNX.stat().st_size / 2 ** 20, "int8": ONNX8.stat().st_size / 2 ** 20}}


def main():
    prep = json.loads((CACHE / "prepare.json").read_text())
    if not (CACHE / "prepare_all10.json").exists():
        from .prepare import all10 as _all10
        _all10()
    all10 = json.loads((CACHE / "prepare_all10.json").read_text())["locations"]
    f1 = np.array([np.abs(v["shifts_px"][0]) for v in all10.values()])
    rest = np.array([np.abs(v["shifts_px"][1:]) for v in all10.values()])
    test = json.loads((RES / "test.json").read_text())
    rows = test["rows"]
    train = json.loads((RES / "n2n_train.json").read_text())
    out = {
        "data": {"dataset": "Sarrocco et al. 2026, Zenodo 22914426 (CC BY 4.0): Spectralis ART10, 6 healthy subjects, 132 locations",
                 "split": prep["n_locations"], "frames_used_per_location": 9,
                 "frame_001_lateral_shift_px": {"mean": float(f1[:, 1].mean()), "max": float(f1[:, 1].max())},
                 "frames_002_010_lateral_shift_px": {"mean": float(rest[..., 1].mean()), "max": float(rest[..., 1].max())},
                 "after_registration_abs_shift_px_p95": prep["abs_shift_px_p95"],
                 "missing_fraction_mean": prep["missing_fraction_mean"]},
        "baselines": json.loads((RES / "baselines.json").read_text()),
        "noise_between_repeats": json.loads((RES / "noise.json").read_text()),
        "network": {"parameters": train["parameters"], "steps": train["step"], "best_val_psnr_db": train["best_val_db"],
                    "device": train["device"], "args": train["args"]},
        "test": test["summary"],
        "test_paired_psnr": {f"{a} - {b}": paired(rows, a, b) for a, b in
                             [("n2n", "bm3d"), ("n2n", "nlm"), ("bm3d", "nlm"), ("n2n", "input"),
                              ("bm3d_psd", "bm3d"), ("n2n", "bm3d_psd")]},
        "test_paired_ssim": {f"{a} - {b}": paired(rows, a, b, "ssim") for a, b in [("n2n", "bm3d"), ("n2n", "nlm")]},
        "frames": json.loads((RES / "frames.json").read_text())["summary"],
        "duke": json.loads((RES / "duke.json").read_text())["summary"],
    }
    if (RES / "flow.json").exists():
        fl = json.loads((RES / "flow.json").read_text())
        out["flow"] = {k: v for k, v in fl.items() if k != "rows"}
        raw = {r["id"]: r["contrast"] for r in fl["rows"] if r["method"] == "input"}
        for name in ("nlm", "bm3d", "n2n"):
            c = {r["id"]: r["contrast"] for r in fl["rows"] if r["method"] == name}
            out["flow"][f"{name} kept"] = {
                "ratio_of_mean_contrasts": float(np.mean(list(c.values())) / np.mean(list(raw.values()))),
                "locations_below_raw": int(sum(c[k] < raw[k] for k in c)), "n_locations": len(c)}
    if (RES / "n2n_int8.onnx").exists():
        out["int8"] = int8_check()
    if (RES / "latency.json").exists():
        out["latency"] = json.loads((RES / "latency.json").read_text())
    (ROOT / "results3.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("test_paired_psnr", "test_paired_ssim")}, indent=1))
    if "int8" in out:
        print(json.dumps(out["int8"], indent=1))


if __name__ == "__main__":
    main()
