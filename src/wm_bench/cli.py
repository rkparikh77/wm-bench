"""wm-bench run --model module:factory --data <dir | synthetic>"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys

from .bench import run, to_markdown, turn_calibration
from .episodes import load_comma2k19, synthetic_episodes
from .models import CopyLast


def main(argv=None):
    ap = argparse.ArgumentParser(prog="wm-bench")
    p = ap.add_subparsers(dest="cmd", required=True).add_parser("run", help="benchmark a model and write JSON + Markdown")
    p.add_argument("--model", required=True, help="module:factory; factory() returns an object with predict_next")
    p.add_argument("--data", required=True, help="comma2k19-layout folder of <segment>/frames.npy + log.npz, or 'synthetic'")
    p.add_argument("--episodes", type=int, default=64)
    p.add_argument("--horizon", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results", help="output folder for wm_bench.json and wm_bench.md")
    a = ap.parse_args(argv)
    sys.path.insert(0, os.getcwd())                                    # so a model defined in a local file can be imported
    module, _, factory = a.model.partition(":")
    if not factory:
        ap.error("--model must look like module:factory")
    model = getattr(importlib.import_module(module), factory)()
    eps = (synthetic_episodes(a.episodes, a.horizon, seed=a.seed) if a.data == "synthetic"
           else load_comma2k19(a.data, a.episodes, a.horizon, seed=a.seed))
    results = {a.model: run(model, eps, seed=a.seed), "CopyLast": run(CopyLast(), eps, seed=a.seed)}
    md = to_markdown(results)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "wm_bench.json"), "w") as f:
        json.dump({"data": "synthetic" if a.data == "synthetic" else os.path.basename(os.path.normpath(a.data)),
                   "data_check": turn_calibration(eps), "results": results}, f, indent=1)
    with open(os.path.join(a.out, "wm_bench.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
