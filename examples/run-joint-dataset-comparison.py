"""Run the joint Python interface from a study JSON with prepared local assets."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys

import lhapdf
import physics_agent
from physics_agent.state.records import sha256
from physics_agent.tools.nnpdf_joint_comparison import (
    ErrorExclusion,
    ExperimentalErrorPolicy,
    FixedT0,
    JointPoint,
    RegisteredDataset,
    compare_nnpdf_datasets,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--profile", type=Path, help="native NNPDF profile YAML")
    parser.add_argument("--additional-pdf", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    config = json.loads(args.config.read_text())
    effective = {**config, "pdfs": [*config["pdfs"], *args.additional_pdf]}
    options = dict(effective)
    datasets = []
    for item in options.pop("datasets"):
        errors = dict(item["errors"])
        errors["exclusions"] = [ErrorExclusion(**rule) for rule in errors.get("exclusions", [])]
        datasets.append(RegisteredDataset(**{**item, "errors": ExperimentalErrorPolicy(**errors)}))
    if options.get("t0") is not None:
        options["t0"] = FixedT0(**options["t0"])
    if "groups" in options:
        options["groups"] = {name: [JointPoint(*point) for point in points]
                             for name, points in options["groups"].items()}

    package = Path(physics_agent.__file__).resolve()
    worktree = Path(__file__).resolve().parents[1]
    if package != worktree / "src/physics_agent/__init__.py":
        raise SystemExit(f"Import from this checkout with PYTHONPATH=src. Found {package}")
    lhapdf.setVerbosity(0)
    print(f"physics_agent={package}", flush=True)
    print(f"joint comparison: {len(datasets)} datasets, PDFs {effective['pdfs']}", flush=True)
    result = compare_nnpdf_datasets(datasets, profile=args.profile, **options)
    result["execution"] = {
        "python": platform.python_version(), "python_executable": sys.executable,
        "packages": {name: version(name) for name in ("nnpdf", "numpy", "scipy", "pandas", "pineappl", "reportengine")},
        "lhapdf": lhapdf.version(), "lhapdf_paths": lhapdf.paths(), "physics_agent_import": str(package),
        "command_argv": [sys.executable, *sys.argv], "working_directory": str(Path.cwd()),
        "output_directory": str(args.output.resolve()),
        "profile": (None if args.profile is None else
                    {"path": str(args.profile.resolve()), "sha256": sha256(args.profile)}),
        "config_source": {"path": str(args.config.resolve()), "sha256": sha256(args.config)},
        "threads": {key: os.environ.get(key) for key in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS",
        )},
    }
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(json.dumps(effective, indent=2) + "\n")
    (args.output / "comparison.json").write_text(payload)
    for name, compared in result["comparisons"].items():
        chi = compared["groups"]["all"]
        print(f"{name}: {len(compared['member_ids'])} members, "
              f"member-0 chi2/{chi['npoints']} = {chi['chi2_member0_per_point']:.10f}")
    print(f"Shared covariance SHA-256: {result['covariance_provenance']['sha256']}")


if __name__ == "__main__":
    main()
