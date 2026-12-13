"""
Principal pipeline
"""
from __future__ import annotations

import json
import sys

from .data import CACHE, RES


def forget_network_results():
    for name in ("test.json", "flow_rows.json"):
        p = RES / name
        if p.exists():
            d = json.loads(p.read_text())
            rows = d["rows"] if isinstance(d, dict) else d
            rows = [r for r in rows if r["method"] != "n2n"]
            p.write_text(json.dumps({"rows": rows} if isinstance(d, dict) else rows))
    for name in ("frames.json", "duke.json", "flow.json"):
        (RES / name).unlink(missing_ok=True)


def main():
    retrain = "--retrain" in sys.argv
    from . import evaluate, export, figures, flowcheck, prepare, train
    if not (CACHE / "stacks_test.npz").exists():
        prepare.main()
    if not (RES / "baselines.json").exists():
        evaluate.tune()
    if retrain or not (RES / "n2n_best.pt").exists():
        train.main(["--steps", "8000", "--batch", "16", "--crop", "128", "--fresh"])
        forget_network_results()
    if not (RES / "test.json").exists() or retrain:
        evaluate.test()
    if not (RES / "frames.json").exists():
        evaluate.frames()
    if not (RES / "duke.json").exists():
        evaluate.duke()
    if not (RES / "flow.json").exists():
        flowcheck.run()
    export.main()
    export.latency()
    figures.fig_target(); figures.fig_methods(); figures.fig_frames(); figures.fig_flow(); figures.fig_duke()
    from . import results3
    results3.main()


if __name__ == "__main__":
    main()
