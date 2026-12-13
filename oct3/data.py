from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "config.json").read_text())
DATA = ROOT / CFG["data_dir"]
CACHE = ROOT / "cache"
RES = ROOT / "results"
CACHE.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)


def save_stacks(split, stacks):
    arrays = {f"r{i}": s["repeats"].astype(np.float32) for i, s in enumerate(stacks)}
    meta = [{k: v for k, v in s.items() if k != "repeats"} for s in stacks]
    np.savez(CACHE / f"stacks_{split}.npz", **arrays)
    (CACHE / f"stacks_{split}.json").write_text(json.dumps(meta, indent=1))


def load_stacks(split):
    meta = json.loads((CACHE / f"stacks_{split}.json").read_text())
    with np.load(CACHE / f"stacks_{split}.npz") as z:
        return [dict(m, repeats=z[f"r{i}"]) for i, m in enumerate(meta)]
