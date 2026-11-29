"""Prepare, train, evolve or postselect one immutable native runcard."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from physics_agent.tools.pdf_fitting import NativeFit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("worker_monitor", type=Path)
    phase = parser.add_subparsers(dest="phase", required=True)
    phase.add_parser("prepare").add_argument("runcard", type=Path)
    phase.add_parser("train").add_argument("replica", type=int)
    phase.add_parser("evolve").add_argument("operator", type=Path)
    phase.add_parser("postfit")
    args = parser.parse_args()
    root = args.root.resolve()
    study = json.loads(args.study.read_text())
    monitor = args.worker_monitor.resolve(strict=True)

    def launch(command, *, cwd, env, log):
        if args.phase == "train":
            capture = Path(__file__).with_name("native_train.py").resolve()
            command = [sys.executable, capture, root / f"capture-{args.replica}", "--", *command[1:]]
        bounds = [
            sys.executable, monitor, "--rss-kib", "2097152", "--as-kib", "4194304",
            "--log", log, "--result", log.with_suffix(".resources.json"), "--",
        ]
        return subprocess.run([*bounds, *command], cwd=cwd, env=env).returncode

    fit = NativeFit(root, launcher=launch)
    if args.phase == "prepare":
        fit = NativeFit.create(root, args.runcard, study["fit_name"], launcher=launch)
        record = fit.prepare(download_eko=False)
    elif args.phase == "train":
        if args.replica not in study["replicas"]:
            raise ValueError("replica outside the frozen study")
        record = fit.train(args.replica)
    elif args.phase == "evolve":
        record = fit.evolve(study["replicas"], operator=args.operator, polarized=True)
    else:
        record = fit.postfit(**study["postfit"])
    print(record)


if __name__ == "__main__":
    main()
