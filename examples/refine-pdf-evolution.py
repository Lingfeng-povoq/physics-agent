"""Supplementary native high-x grid and iteration checks on the same reference."""

import argparse
import json
import logging
from pathlib import Path
import runpy
import time

from eko.interpolation import XGrid
import numpy as np

from physics_agent.tools.pdf_evolution import prepare_operator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "refinement", "cache", "records"):
        parser.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    baseline = json.loads(a.config.read_text())["operators"]
    refinement = json.loads(a.refinement.read_text())
    cards = runpy.run_path(str(Path(__file__).with_name("prepare-pdf-evolution.py")))["cards"]
    high = refinement["high_x_nodes"]
    logging.basicConfig(level=logging.INFO)
    with a.records.open("x") as log:
        for name, base in (("ff-tail-dense", "ff-fine"), ("vf-tail-dense", "vf-fine"),
                           ("round-forward-precision", refinement["precision"]["original"])):
            theory, op = cards(baseline[base])
            if name.endswith("dense"):
                nodes = np.r_[op.xgrid.raw, np.linspace(high["start"], high["stop"], high["count"]), high["additional"]]
                op.xgrid = XGrid(np.unique(nodes), log=op.configs.interpolation_is_log)
            else:
                op.mugrid = [tuple(refinement["precision"]["target"])]
                op.configs.ev_op_iterations = refinement["precision"]["iterations"]
            start = time.monotonic()
            print(f"starting native {name}", flush=True)
            artifact = prepare_operator(theory, op, a.cache)
            log.write(json.dumps({"name": name, "path": str(artifact.path), "reused": artifact.reused,
                                  **artifact.manifest(), "seconds": time.monotonic()-start}) + "\n")
            log.flush()
            print(f"operator {name} saved", flush=True)


if __name__ == "__main__":
    main()
