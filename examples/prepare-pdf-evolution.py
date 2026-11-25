"""Construct and cache the preregistered native EKO operators."""

import argparse
from copy import deepcopy
import json
import logging
import math
from pathlib import Path
import time

from eko.interpolation import lambertgrid
from eko.io.runcards import OperatorCard, TheoryCard
from ekobox.cards import example

from physics_agent.tools.pdf_evolution import prepare_operator


def cards(settings):
    theory, operator = deepcopy(example.theory().raw), deepcopy(example.operator().raw)
    order, scheme = settings["order"], settings["scheme"]
    theory.update(order=[order, 0], matching_order=[order-1, 0])
    if scheme == "release":
        masses, ratios = (1.51, 4.92, 172.5), (1., 1., math.inf)
        theory["couplings"].update(alphas=.118, ref=[91.2, 5])
    else:
        masses = math.sqrt(2), 4.5, 175
        ratios = (0, math.inf, math.inf) if scheme == "fixed" else (1., 1., 1.)
        theory["couplings"].update(alphas=.35, ref=[math.sqrt(2) if order == 1 else 1.3,
                                                  4 if scheme == "fixed" else 3])
    theory["heavy"].update(masses=[[m, math.nan] for m in masses], matching_ratios=list(ratios))
    operator.update(init=settings["init"], mugrid=settings["targets"],
                    xgrid=lambertgrid(settings["grid"], settings["xmin"]).tolist())
    operator["configs"].update(n_integration_cores=1, inversion_method=settings.get("inversion"),
                               evolution_method="truncated" if scheme == "release" else "iterate-exact",
                               ev_op_iterations=1 if scheme == "release" or order == 3 else 10)
    return TheoryCard.from_dict(theory), OperatorCard.from_dict(operator)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    logging.basicConfig(level=logging.INFO)
    with args.records.open("x") as log:
        for name in args.only or config["operators"]:
            started = time.monotonic()
            print(f"starting native operator {name}", flush=True)
            op = prepare_operator(*cards(config["operators"][name]), args.cache)
            record = {"name": name, "path": str(op.path), "reused": op.reused,
                      **op.manifest(), "seconds": time.monotonic()-started}
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            print(f"operator {name} saved: {record['seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
