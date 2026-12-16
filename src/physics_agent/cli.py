"""Command line interface; the LLM harness lives outside this package."""

import argparse
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from physics_agent.state.records import event, files_record, now, sha256, write_json
from physics_agent.tools.assets import prepare_assets, verify_assets
from physics_agent.validation.contracts import load_task
from physics_agent.workflows.processes import stop_process_group
from physics_agent.workflows.recovery import process_identity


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
        manifest["process_identity"] = process_identity(process.pid)
        write_json(output / "manifest.json", manifest)
        try:
            code = process.wait(timeout=task["execution"]["timeout_seconds"])
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            stop_process_group(process)
            code = 124 if isinstance(exc, subprocess.TimeoutExpired) else 130
            write_json(output / "error.json", {"type": type(exc).__name__, "message": "Worker stopped; partial outputs do not constitute a completed result"})
    result_path = output / "result.json"
    if result_path.exists() and code in {0,3}:
        result = json.loads(result_path.read_text())
        manifest["status"] = result["status"]
        manifest["reference_validation"] = result["reference_validation"]["status"]
    else:
        manifest["status"] = "timed_out" if code == 124 else ("interrupted" if code == 130 else "failed")
    manifest.update(finished_at=now(), returncode=code)
    event(output, "worker_finished", returncode=code)
    manifest["artifacts"] = files_record([p for p in output.rglob("*") if p.name != "manifest.json"], output)
    write_json(output / "manifest.json", manifest)
    return manifest, code


def main(argv=None):
    parser = argparse.ArgumentParser(description="NNPDF research task executor. Use with an external LLM harness.")
    commands = parser.add_subparsers(dest="command", required=True)
    diagnosis = commands.add_parser("doctor", help="Inspect installed scientific dependencies")
    diagnosis.add_argument("--fingerprint", action="store_true", help="Record the benchmark's numerical runtime identity")
    diagnosis.add_argument("--task", type=Path)
    diagnosis.add_argument("--assets-dir", type=Path, default=Path("data"))
    for name in ["plan", "prepare", "run"]:
        command = commands.add_parser(name)
        command.add_argument("task", type=Path)
        if name in {"prepare", "run"}:
            command.add_argument("--assets-dir", type=Path, default=Path("data"))
        if name == "run":
            command.add_argument("--runs-dir", type=Path, default=Path("runs"))
        if name == "prepare":
            command.add_argument("--offline", action="store_true", help="Verify prepared inputs without downloading or extracting")
    benchmark = commands.add_parser("benchmark", help="Run a frozen benchmark through native CLI, independent acceptance and reporting")
    benchmark.add_argument("benchmark_id")
    benchmark.add_argument("--repository-root", type=Path, default=Path.cwd())
    benchmark.add_argument("--assets-dir", type=Path, default=Path("data"))
    benchmark.add_argument("--runs-dir", type=Path, default=Path("runs"))
    benchmark.add_argument("--offline", action="store_true")
    benchmark.add_argument("--preparation-timeout", type=int, default=1800)
    resume = commands.add_parser("resume", help="Continue a benchmark in a new directory, reusing verified completed stages")
    resume.add_argument("run_directory", type=Path)
    resume.add_argument("--repository-root", type=Path, default=Path.cwd())
    resume.add_argument("--assets-dir", type=Path, help="Defaults to the source attempt's asset directory")
    resume.add_argument("--runs-dir", type=Path, help="Defaults to the source attempt's parent directory")
    resume.add_argument("--offline", action="store_true")
    resume.add_argument("--preparation-timeout", type=int, default=1800)
    resume.add_argument("--from-stage", choices=["calculation", "native", "acceptance", "report"],
                        help="Force this stage and its dependants to execute; earlier stages still require valid evidence")
    from physics_agent.workflows import review
    review.register(commands)
    status = commands.add_parser("status")
    status.add_argument("run_directory", type=Path)
    fit = commands.add_parser("fit", help="Plan, run or resume a bounded native fit")
    actions = fit.add_subparsers(dest="action", required=True)
    actions.add_parser("plan").add_argument("config", type=Path)
    start = actions.add_parser("run")
    start.add_argument("config", type=Path)
    start.add_argument("--output", type=Path, required=True)
    restart = actions.add_parser("resume")
    restart.add_argument("output", type=Path)
    for action in (start, restart):
        action.add_argument("--pause-after", type=int, help="Stop after N completed training candidates")
    replay = commands.add_parser("replay", help="Audit a frozen global fit without native execution")
    replay.add_argument("case", choices=["nn40-local50"])
    replay.add_argument("--archive", type=Path, required=True)
    replay.add_argument("--supplement", type=Path, required=True)
    replay.add_argument("--output", type=Path, required=True, help="New directory for audit records")
    moments = commands.add_parser("moments", help="Integrate member-resolved moments using local LHAPDF grids")
    moments.add_argument("task", type=Path)
    moments.add_argument("--output", type=Path, required=True, help="New output directory; existing directories are not overwritten")
    moments.add_argument("--pdf-path", type=Path, action="append", default=[], help="Local LHAPDF data root; repeat for multiple roots")
    args = parser.parse_args(argv)
    try:
        code = 0
        if args.command == "doctor":
            if args.fingerprint:
                if args.task is None:
                    raise ValueError("doctor --fingerprint requires --task")
                os.environ["LHAPDF_DATA_PATH"] = str(args.assets_dir.resolve() / "pdfsets") + ":" + os.environ.get("LHAPDF_DATA_PATH", "")
            value = doctor()
            code = 0 if value["ready"] else 2
            if args.fingerprint and value["ready"]:
                from physics_agent.workflows.recovery import capture_runtime
                value["runtime_fingerprint"] = capture_runtime(load_task(args.task))
        elif args.command == "fit":
            from physics_agent.workflows.fit import command as fit_command
            value, code = fit_command(args)
        elif args.command in {"roles", "review"}:
            try:
                value, code = review.command(args)
            except ModuleNotFoundError as exc:
                raise ValueError(f"Missing {exc.name}. Install physics-agent[replay] for numerical reviews.") from exc
        elif args.command == "status":
            filename = "workflow.json" if (args.run_directory / "workflow.json").is_file() else "manifest.json"
            value = json.loads((args.run_directory / filename).read_text())
            if value.get("schema") == "research-handoff/v1":
                from physics_agent.workflows.handoff import inspect_run
                value = inspect_run(args.run_directory)
        elif args.command in {"benchmark", "resume"}:
            from physics_agent.workflows.benchmark import run_benchmark, resume_benchmark
            if args.command == "benchmark":
                result, code = run_benchmark(args.benchmark_id, args.repository_root, args.runs_dir,
                                             args.assets_dir, offline=args.offline,
                                             preparation_timeout=args.preparation_timeout)
            else:
                result, code = resume_benchmark(args.run_directory, args.repository_root, args.runs_dir,
                                                args.assets_dir, offline=args.offline,
                                                preparation_timeout=args.preparation_timeout,
                                                from_stage=args.from_stage)
            value = {key: result[key] for key in ["benchmark_id", "status", "returncode", "workflow_directory",
                     "calculation_status", "native_execution_status", "independent_acceptance",
                     "reference_validation", "agent_autonomy_evaluation", "failure"]}
            report = Path(result["workflow_directory"]) / "report.md"
            value["report"] = str(report) if report.is_file() and result["stages"][-1]["status"] == "completed" else None
            value["stage_execution"] = {stage["name"]: stage.get("execution", "not_started") for stage in result["stages"]}
            if "resume" in result:
                value["resume"] = result["resume"]
        elif args.command == "replay":
            try:
                from physics_agent.workflows.replay import run_replay
            except ModuleNotFoundError as exc:
                raise ValueError(f"Missing {exc.name}. Install the replay extra with pip install '.[replay]'") from exc
            result = run_replay(args.archive, args.supplement, args.output)
            code = result["returncode"]
            value = {k: result[k] for k in ("case", "status", "stage", "global_per_point", "accepted",
                                            "returncode", "error") if k in result}
            value["run_directory"] = str(args.output.resolve())
        elif args.command == "moments":
            from physics_agent.workflows.moments import run_moments
            result, code = run_moments(args.task, args.output, args.pdf_path)
            value = {key: result[key] for key in ("task", "status", "returncode", "run_directory", "reference_validation")}
            value["requested_checks_passed"] = result.get("requested_checks_passed")
            if "error" in result:
                value["error"] = result["error"]
        else:
            task = load_task(args.task)
            if args.command == "plan":
                value = {"name": task["name"], "objective": task["objective"], "backend": task["backend"], "reference": task["reference"],
                         "steps": ["prepare pinned assets", "verify inputs and versions", "run native NNPDF calculation", "numerical cross-check", "compare published references", "write result and provenance"],
                         "download_budget_bytes": sum(a["max_bytes"] for a in task["assets"]), "execution": task["execution"],
                         "requires": task["inputs"], "expected": task["validation"]["expected"]}
            elif args.command == "prepare":
                receipts = (verify_assets if args.offline else prepare_assets)(task, args.assets_dir)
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
