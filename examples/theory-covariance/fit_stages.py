"""Train and publish one already prepared arm via NativeFit."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from physics_agent.tools.pdf_fitting import NativeFit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("run","study","worker","pdfsets"):
        p.add_argument(field,type=Path)
    a = p.parse_args()
    study = json.loads(a.study.read_text())
    hook = Path(__file__).resolve().with_name("native_capture.py")
    worker = a.worker.resolve(strict=True)

    def launch(argv, *, cwd, env, log):
        actual = argv
        if argv[0] == "n3fit":
            actual = [sys.executable, str(hook), str(cwd / f"capture-replica-{argv[-1]}"), "--", *argv[1:]]
        log.with_suffix(".effective-command.json").write_text(json.dumps(actual, indent=2)+"\n")
        return subprocess.run([sys.executable, str(worker), "--rss-kib", "2097152", "--as-kib", "4194304",
                               "--log", str(log), "--result", str(log.with_suffix(".resources.json")),
                               "--", *actual], cwd=cwd, env=env, check=False).returncode

    run = NativeFit(a.run, launcher=launch)
    for i in study["replicas"]:
        run.train(i)
    run.evolve(study["replicas"])
    run.postfit(**study["postfit"])
    (a.pdfsets / run.output.name).symlink_to(run.output / "postfit" / run.output.name)


if __name__ == "__main__":
    main()
