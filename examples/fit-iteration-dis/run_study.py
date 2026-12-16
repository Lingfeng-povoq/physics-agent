"""Run the two registered HERA rounds and their common-data diagnostics."""

import argparse
import fcntl
import os
import subprocess
import sys
from pathlib import Path

from ruamel.yaml import YAML

from physics_agent.state.records import files_record, sha256, write_json
from physics_agent.validation.fit_study import plan
from physics_agent.workflows.fit import run
from physics_agent.workflows.recovery import read_json

HERE = Path(__file__).resolve().parent
STUDY = HERE / "study.json"


def fit(path, config):
    expected = plan(config)["study"]
    if (path / "workflow.json").exists():
        if expected != read_json(path / "study.json"):
            raise ValueError(f"study changed: {path}")
        result = run(path)
    else:
        result = run(path, config=config)
    if result["status"] != "completed":
        raise RuntimeError(f"fit {result['status']}, inspect {path / 'workflow.json'}")
    return result


def diagnostics(root, name, script, *args):
    # Each attempt owns its logs and outputs, including a failed weight reconstruction.
    parent = root / name
    parent.mkdir(exist_ok=True)
    path = parent / f"{len(list(parent.iterdir())) + 1:04d}"
    path.mkdir()
    output = path / "output"
    command = [sys.executable, str(HERE / script), *map(str, args), str(STUDY), str(output)]
    write_json(path / "command.json", command)
    with (path / "command.log").open("xb") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    return output


def execute(root, round1):
    study = read_json(STUDY)
    first, second = study["names"]
    config = HERE / "fit.json"
    base = read_json(config)
    pool = base["pool"]
    if (
        base["name"] != first
        or base["veto"] != {k: v for k, v in study["postfit"].items() if k != "minimum"}
        or pool["minimum"] != study["postfit"]["minimum"]
        or pool["initial"] != pool["maximum"]
        or list(range(1, pool["maximum"] + 1)) != study["replicas"]
    ):
        raise ValueError("fit.json and study.json disagree")
    a = fit(round1, config)
    # Keep vp-nextfitruncard's fit lookup private to this study.
    results = root / "results"
    results.mkdir(exist_ok=True)
    visible = results / first
    if not visible.is_symlink():
        visible.symlink_to(a["native_fit"], target_is_directory=True)
    if visible.resolve(strict=True) != Path(a["native_fit"]):
        raise ValueError("source fit changed")
    profile = YAML(typ="safe").load(Path(os.environ["NNPDF_PROFILE_PATH"]))
    profile["results_path"] = str(results)
    private = root / "profile.yaml"
    YAML().dump(profile, private)
    os.environ["NNPDF_PROFILE_PATH"] = str(private)
    os.environ["LHAPDF_DATA_PATH"] = os.pathsep.join(
        [str(Path(a["set_directory"]).parent), os.environ.get("LHAPDF_DATA_PATH", "")]
    )
    revision = root / "iteration.json"
    inputs = {
        "study": sha256(STUDY),
        "source": sha256(Path(a["native_fit"]) / "filter.yml"),
        "release": sha256(Path(a["readback"]).parent / "receipt.json"),
    }
    if not revision.exists():
        out = diagnostics(root, "iteration", "iterate.py", a["native_fit"])
        card = out / f"{first}_iterated.yaml"
        write_json(revision, {"inputs": inputs, "path": str(card), "sha256": sha256(card)})
    iteration = read_json(revision)
    card = Path(iteration["path"])
    if iteration["inputs"] != inputs or sha256(card) != iteration["sha256"]:
        raise ValueError("iteration evidence changed")
    next_config = root / "round2.json"
    spec = dict(base, name=second, t0=first, runcard=str(card), sha256=iteration["sha256"])
    if not next_config.exists():
        write_json(next_config, spec)
    if read_json(next_config) != spec:
        raise ValueError("second-round definition changed")
    b = fit(root / "round2", next_config)
    os.environ["LHAPDF_DATA_PATH"] = (
        str(Path(b["set_directory"]).parent) + os.pathsep + os.environ["LHAPDF_DATA_PATH"]
    )
    analyses = [
        diagnostics(
            root, f"analysis-{i}", "analyse.py", result["native_fit"], result["pretrain"], a["pretrain"]
        )
        for i, result in enumerate([a, b], 1)
    ]
    output = diagnostics(root, "comparison", "compare.py", *analyses)
    return summarize(root, analyses, output)


def summarize(root, analyses, output):
    comparison = read_json(output / "comparison.json")
    passed = all(comparison["stability"]["passed"].values())
    checks = {}
    for path in analyses:
        meta = read_json(path / "analysis.json")
        diagnostics = {r: row["off_node_readback"] for r, row in meta["members"].items()}
        failures = {r: len(d["failures"]) for r, d in diagnostics.items() if d["failures"]}
        checks[meta["fit"]] = {
            "failing_off_node_counts_by_candidate": failures,
            "max_abs_off_node_delta": max(d["max_abs"] for d in diagnostics.values()),
            "max_abs_delta_chi2_per_point": max(
                abs(d["change_in_real_chi2_per_point_using_grid"]) for d in diagnostics.values()
            ),
            "integration_warning": "IntegrationWarning" in (path.parent / "command.log").read_text(),
        }
    review = any(
        row["integration_warning"] or row["failing_off_node_counts_by_candidate"]
        for row in checks.values()
    )
    summary = {
        "comparison": str(output),
        "stability_passed": passed,
        "review_required": review or not passed,
        "diagnostics": checks,
        "artifacts": files_record(output.glob("*"), root),
    }
    write_json(output.parent / "summary.json", summary)
    print(output / "comparison.json")
    if summary["review_required"]:
        print("Diagnostics require review:", output.parent / "summary.json")
    return 0 if passed else 3


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--round1", type=Path, help="use an existing matching first-round workflow")
    args = p.parse_args()
    root = args.directory.resolve()
    root.mkdir(parents=True, exist_ok=True)
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "TF_NUM_INTRAOP_THREADS",
        "TF_NUM_INTEROP_THREADS",
    ):
        os.environ[key] = "1"
    os.environ.pop("PYTHONOPTIMIZE", None)
    with (root / ".iteration.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sys.exit(execute(root, (args.round1 or root / "round1").resolve()))
