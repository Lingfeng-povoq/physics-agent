"""Command line interface; the LLM harness lives outside this package."""

import argparse
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import uuid

from physics_agent.state.records import event, files_record, now, sha256, write_json
from physics_agent.tools.assets import prepare_assets
from physics_agent.validation.contracts import load_task


def doctor():
    result = {"python": sys.version.split()[0], "python_executable": sys.executable, "dependencies": {}}
    for name in ["nnpdf", "numpy", "scipy", "reportengine", "matplotlib"]:
        try:
            result["dependencies"][name] = {"installed": True, "version": metadata.version(name)}
        except metadata.PackageNotFoundError:
            result["dependencies"][name] = {"installed": False}
    try:
        import lhapdf
        result["dependencies"]["lhapdf"] = {"installed": True, "version": lhapdf.version(), "paths": lhapdf.paths()}
    except (ImportError, OSError) as exc:
        result["dependencies"]["lhapdf"] = {"installed": False, "error": str(exc)}
    result["ready"] = all(v["installed"] for v in result["dependencies"].values())
    result["note"] = "Dependency presence does not certify a scientific result. Run a published benchmark."
    return result


def run_task(task_path, runs_root, assets_root):
    task = load_task(task_path)
    output = Path(runs_root).resolve() / f"{task['name']}-{uuid.uuid4().hex[:10]}"
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "task.json", task)
    manifest = {"schema_version": 1, "task": task["name"], "started_at": now(), "status": "running",
                "task_sha256": sha256(output / "task.json"), "run_directory": str(output), "assets_directory": str(Path(assets_root).resolve()),
                "claim_scope": task["reference"]["scope"], "reference_validation": "not_assessed"}
    write_json(output / "manifest.json", manifest)
    event(output, "started")
    env = os.environ.copy()
    for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"]:
        env[key] = str(task["execution"]["threads"])
    command = [sys.executable, "-m", "physics_agent.workflows.reproduce", str(output / "task.json"), str(output), str(Path(assets_root).resolve())]
    with (output / "stdout.log").open("w") as stdout, (output / "stderr.log").open("w") as stderr:
        process = subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
        try:
            code = process.wait(timeout=task["execution"]["timeout_seconds"])
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            code = 124 if isinstance(exc, subprocess.TimeoutExpired) else 130
            write_json(output / "error.json", {"type": type(exc).__name__, "message": "Worker stopped; partial outputs do not constitute a completed result"})
    result_path = output / "result.json"
    if result_path.exists() and code in {0,3}:
        result = json.loads(result_path.read_text())
        manifest["status"] = result["status"]
        manifest["reference_validation"] = result["reference_validation"]["status"]
    else:
        manifest["status"] = "timed_out" if code == 124 else "failed"
    manifest.update(finished_at=now(), returncode=code)
    event(output, "worker_finished", returncode=code)
    manifest["artifacts"] = files_record([p for p in output.rglob("*") if p.name != "manifest.json"], output)
    write_json(output / "manifest.json", manifest)
    return manifest, code


def main(argv=None):
    parser = argparse.ArgumentParser(description="NNPDF research task executor. Use with an external LLM harness.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Inspect installed scientific dependencies")
    for name in ["plan", "prepare", "run"]:
        command = commands.add_parser(name)
        command.add_argument("task", type=Path)
        if name in {"prepare", "run"}:
            command.add_argument("--assets-dir", type=Path, default=Path("data"))
        if name == "run":
            command.add_argument("--runs-dir", type=Path, default=Path("runs"))
    status = commands.add_parser("status")
    status.add_argument("run_directory", type=Path)
    args = parser.parse_args(argv)
    try:
        code = 0
        if args.command == "doctor":
            value = doctor()
            code = 0 if value["ready"] else 2
        elif args.command == "status":
            value = json.loads((args.run_directory / "manifest.json").read_text())
        else:
            task = load_task(args.task)
            if args.command == "plan":
                value = {"name": task["name"], "objective": task["objective"], "backend": task["backend"], "reference": task["reference"],
                         "steps": ["prepare pinned assets", "verify inputs and versions", "run native NNPDF calculation", "numerical cross-check", "compare published references", "write result and provenance"],
                         "download_budget_bytes": sum(a["max_bytes"] for a in task["assets"]), "execution": task["execution"],
                         "requires": task["inputs"], "expected": task["validation"]["expected"]}
            elif args.command == "prepare":
                receipts = prepare_assets(task, args.assets_dir)
                value = {"status": "prepared", "assets_directory": str(args.assets_dir.resolve()), "assets": [r["asset"]["name"] for r in receipts]}
            else:
                value, code = run_task(args.task, args.runs_dir, args.assets_dir)
                value = {key:value[key] for key in ["task", "status", "reference_validation", "returncode", "run_directory"]}
        print(json.dumps(value, ensure_ascii=False, indent=2))
        return code
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(json.dumps({"status": "error", "error_type": type(exc).__name__, "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
