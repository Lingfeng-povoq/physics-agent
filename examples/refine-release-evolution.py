"""Check published-grid sensitivity with a preregistered native card refinement."""

import argparse
import json
import logging
from pathlib import Path
import runpy
import time

from physics_agent.tools.pdf_evolution import prepare_operator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config","plan","cache","records"):
        parser.add_argument("--"+flag,type=Path,required=True)
    a = parser.parse_args()
    data, plan = (json.loads(p.read_text()) for p in (a.config,a.plan))
    cards = runpy.run_path(str(Path(__file__).with_name("prepare-pdf-evolution.py")))["cards"]
    settings = dict(data["operators"][plan["source_case"]])
    if "grid" in plan:
        settings["grid"] = plan["grid"]
    theory, operator = cards(settings)
    operator.configs.ev_op_iterations = plan["iterations"]
    logging.basicConfig(level=logging.INFO)
    start = time.monotonic()
    artifact = prepare_operator(theory,operator,a.cache)
    with a.records.open("x") as stream:
        stream.write(json.dumps({"name":plan.get("name","release-refined"),"path":str(artifact.path),"reused":artifact.reused,
                                 **artifact.manifest(),"seconds":time.monotonic()-start})+"\n")


if __name__=="__main__":
    main()
