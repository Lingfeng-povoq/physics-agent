#!/usr/bin/env python
"""Run a single stage in an isolated native fit directory with a site launcher."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from physics_agent.tools.pdf_fitting import NativeFit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("stage", choices=("prepare", "train", "evolve", "postfit", "analyse"))
    parser.add_argument("--runcard", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--study", type=Path)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--analysis", type=Path)
    parser.add_argument("--analysis-attempt", type=int, default=1)
    parser.add_argument("--replica", type=int)
    args = parser.parse_args()
    worker = args.worker.resolve(strict=True)

    def launch(argv, *, cwd, env, log):
        fields = {parts[0].rstrip(":"): int(parts[1]) for line in
                  Path("/proc/meminfo").read_text().splitlines() if (parts := line.split())}
        with log.with_suffix(".admission.json").open("x") as stream:
            json.dump({"mem_available_KiB": fields["MemAvailable"],
                       "mem_total_KiB": fields["MemTotal"]}, stream, indent=2)
        return subprocess.run([
            sys.executable, str(worker), "--rss-kib", "2097152", "--as-kib", "4194304",
            "--log", str(log), "--result", str(log.with_suffix(".resources.json")), "--", *argv,
        ], cwd=cwd, env=env, check=False).returncode

    threads = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS")
    env = {**os.environ, **dict.fromkeys(threads, "1")}
    if args.stage == "prepare":
        run = NativeFit.create(args.run, args.runcard, args.name, env=env, launcher=launch)
        run.prepare()
        return
    run = NativeFit(args.run, env=env, launcher=launch)
    if args.stage == "train":
        run.train(args.replica)
        return
    study = json.loads(args.study.read_text())
    if args.stage == "evolve":
        run.evolve(study["replicas"])
    elif args.stage == "postfit":
        run.postfit(**study["postfit"])
    elif args.stage == "analyse":
        directory = "analysis" if args.analysis_attempt == 1 else f"analysis-{args.analysis_attempt}"
        run.analyse([sys.executable, args.analysis.absolute(), run.output, args.study.absolute(),
                     run.root / directory], [f"{directory}/metrics.json"], attempt=args.analysis_attempt)


if __name__ == "__main__":
    main()
