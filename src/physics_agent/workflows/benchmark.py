"""Execute a frozen numerical benchmark, including its independent acceptance.

This is a local, synchronous workflow. It neither runs an LLM nor resumes jobs.
The scientific task and the benchmark's independent checker remain unchanged.
"""

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import uuid

from physics_agent.state.records import event, files_record, now, sha256, write_json
from physics_agent.validation.contracts import load_task
from physics_agent.workflows.processes import stop_process_group


BENCHMARKS = {
    "nnpdf-wplus-jet-v1": {
        "contract.json": "ed1506243182fd077f18ac887f3172a5219e5f9d87a322516a90689873dab64e",
        "check.py": "072d2e504b57bae82c7d26a842620e1fe325f3965dbafe5df92fe307713ba65c",
    }
}
STAGES = ("task", "environment", "assets", "calculation", "native", "acceptance", "report")
THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS",
)
ADVICE = {
    "input_mismatch": "Restore the frozen inputs or define a separate study; do not alter the benchmark to obtain a pass.",
    "environment_error": "Inspect the environment log and docs/environment.md; activate the pinned environment and resolve library paths, then start a new run.",
    "asset_unavailable": "Inspect preparation logs; prepare the specified assets (omit --offline if downloading is intended), then start a new run.",
    "calculation_error": "Inspect the scientific run's error.json and stderr.log before deciding on a correction.",
    "native_execution_error": "Inspect the native CLI logs and its environment; preserve the scientific settings.",
    "missing_evidence": "Inspect the producing stage; a successful process exit alone does not establish completion.",
    "validation_error": "Inspect the checker logs and grade.json; do not edit the checker or reference tolerances.",
    "reference_mismatch": "Compare inputs and numerical evidence with the frozen reference; preserve the reported discrepancy.",
    "timed_out": "Inspect the timed-out stage and its logs; partial outputs are not accepted and no automatic continuation is performed.",
    "interrupted": "The active managed child was stopped. Preserve this attempt and start a new run when ready.",
    "reporting_error": "Inspect the report stage and output directory; acceptance evidence alone is not a complete delivery.",
    "internal_error": "Inspect the recorded exception and stage; correct the responsible implementation before rerunning.",
}


class WorkflowFailure(Exception):
    def __init__(self, category, message, code=2, status="failed"):
        super().__init__(message)
        self.category, self.code, self.status = category, code, status


def read_json(path):
    def reject(value):
        raise ValueError(f"Non-finite JSON constant: {value}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject)


def canonical_hash(value):
    value = json.dumps(value, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def load_benchmark(repository, name):
    """Check identity before environment imports, downloads, or calculations."""
    directory = Path(repository).resolve() / "benchmarks" / name
    if name not in BENCHMARKS:
        raise WorkflowFailure("input_mismatch", f"Unsupported benchmark: {name}")
    try:
        for filename, expected in BENCHMARKS[name].items():
            if sha256(directory / filename) != expected:
                raise ValueError(f"Frozen file changed: {filename}")
        contract = read_json(directory / "contract.json")
        if contract["benchmark_id"] != name:
            raise ValueError("Benchmark ID does not match its registered identity")
        if (directory / "contract.sha256").read_text().split()[0] != BENCHMARKS[name]["contract.json"]:
            raise ValueError("Contract checksum record changed")
        for filename, expected in [
            (contract["input_pins_file"], contract["input_pins_sha256"]),
            (contract["data"]["binning_file"], contract["data"]["binning_sha256"]),
        ]:
            if sha256(directory / filename) != expected:
                raise ValueError(f"Frozen file changed: {filename}")
        task = load_task(Path(repository) / contract["task"]["path"])
        if canonical_hash(task) != contract["task"]["canonical_sha256"]:
            raise ValueError("Task differs from the frozen scientific definition")
        return directory, contract, task
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        raise WorkflowFailure("input_mismatch", str(exc)) from exc


@contextmanager
def handle_termination():
    # The CLI runs on the main thread. Embedded callers keep their own handlers.
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    def interrupt(signum, frame):
        raise KeyboardInterrupt("Received SIGTERM")
    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


class BenchmarkWorkflow:
    def __init__(self, name, repository, runs, assets, *, offline=False, preparation_timeout=1800):
        if name not in BENCHMARKS:
            raise ValueError(f"Unsupported benchmark: {name}")
        if type(preparation_timeout) is not int or not 1 <= preparation_timeout <= 3600:
            raise ValueError("Preparation timeout must be 1 to 3600 seconds")
        self.name, self.repository = name, Path(repository).resolve()
        self.assets = Path(assets).resolve()
        self.offline, self.preparation_timeout = offline, preparation_timeout
        runs = Path(runs).resolve()
        if runs.is_relative_to(self.repository / "benchmarks"):
            raise ValueError("Run outputs must be outside the benchmark definitions")
        self.output = runs / f"{name}-{uuid.uuid4().hex[:10]}"
        self.output.mkdir(parents=True, exist_ok=False)
        self.state = {
            "schema_version": 1, "kind": "benchmark_workflow", "benchmark_id": name,
            "status": "running", "started_at": now(), "workflow_directory": str(self.output),
            "repository_directory": str(self.repository), "assets_directory": str(self.assets),
            "offline": offline, "python_executable": sys.executable,
            "timeouts_seconds": {"environment": 60, "assets": preparation_timeout,
                                 "native": 600, "acceptance": 120},
            "calculation_status": "not_started", "native_execution_status": "not_started",
            "independent_acceptance": "not_assessed", "reference_validation": "not_assessed",
            "agent_autonomy_evaluation": "not_performed", "failure": None,
            "stages": [{"name": name, "status": "pending"} for name in STAGES],
        }
        self.code = 0
        self.save()

    def save(self):
        self.state["updated_at"] = now()
        write_json(self.output / "workflow.json", self.state)

    def command(self, stage, command, timeout, env=None):
        directory = self.output / "stages" / stage
        directory.mkdir(parents=True, exist_ok=True)
        record = {"argv": [str(x) for x in command], "cwd": str(self.repository),
                  "timeout_seconds": timeout, "started_at": now()}
        write_json(directory / "command.json", record)
        child_env = os.environ.copy()
        for key in THREAD_VARIABLES:
            child_env[key] = str(self.task["execution"]["threads"])
        child_env.update(env or {})
        with (directory / "stdout.log").open("w") as stdout, (directory / "stderr.log").open("w") as stderr:
            process = subprocess.Popen(record["argv"], cwd=self.repository, env=child_env,
                                       stdout=stdout, stderr=stderr, start_new_session=True)
            record["pid"] = process.pid
            write_json(directory / "command.json", record)
            try:
                code = process.wait(timeout=timeout)
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                stop_process_group(process)
                category = "timed_out" if isinstance(exc, subprocess.TimeoutExpired) else "interrupted"
                code = 124 if category == "timed_out" else 130
                record.update(returncode=code, finished_at=now(), stopped=True)
                write_json(directory / "command.json", record)
                raise WorkflowFailure(category, f"{stage} stopped; inspect its logs", code, category) from exc
        record.update(returncode=code, finished_at=now())
        write_json(directory / "command.json", record)
        return code

    def task_stage(self):
        self.directory, self.contract, self.task = load_benchmark(self.repository, self.name)
        self.pins = read_json(self.directory / self.contract["input_pins_file"])
        self.state.update(
            benchmark_version=self.contract["version"],
            task_canonical_sha256=canonical_hash(self.task),
            scientific_question=self.contract["scientific_question"],
            claim_scope=self.task["reference"]["scope"],
            reference=self.contract["reference"],
            required_values=self.contract["acceptance"]["published_values"],
        )
        write_json(self.output / "task.json", self.task)
        # Snapshot bytes for review; run the unchanged checker in its source location.
        snapshot = self.output / "benchmark_snapshot"
        snapshot.mkdir()
        for filename in ("contract.json", "contract.sha256", "input-pins.json", "binning.csv", "check.py"):
            (snapshot / filename).write_bytes((self.directory / filename).read_bytes())
        write_json(self.output / "workflow_sources.json",
                   files_record(Path(__file__).resolve().parents[1].rglob("*.py"),
                                Path(__file__).resolve().parents[1]))
        return {"task_snapshot": "task.json", "frozen_files": "benchmark_snapshot"}

    def environment_stage(self):
        code = self.command("environment", [sys.executable, "-m", "physics_agent.cli", "doctor"], 60)
        if code:
            raise WorkflowFailure("environment_error", "Scientific environment diagnosis failed")
        try:
            self.environment = read_json(self.output / "stages/environment/stdout.log")
            actual = {key: self.environment["dependencies"][key].get("version")
                      for key in self.contract["software"]}
        except (ValueError, OSError, KeyError, TypeError) as exc:
            raise WorkflowFailure("environment_error", f"Unreadable dependency diagnosis: {exc}") from exc
        if self.environment.get("ready") is not True or actual != self.contract["software"]:
            raise WorkflowFailure("environment_error", f"Required versions {self.contract['software']}; found {actual}")
        write_json(self.output / "environment_check.json", self.environment)
        return {"diagnosis": "environment_check.json"}

    def assets_stage(self):
        command = [sys.executable, "-m", "physics_agent.cli", "prepare", self.output / "task.json",
                   "--assets-dir", self.assets]
        if self.offline:
            command.append("--offline")
        code = self.command("assets", command, self.preparation_timeout)
        if code:
            error = (self.output / "stages/assets/stderr.log").read_text()[-4000:]
            mismatch = any(word in error.lower() for word in ("checksum", "modified", "conflicting", "definition changed", "structure changed"))
            raise WorkflowFailure("input_mismatch" if mismatch else "asset_unavailable", error.strip())
        for asset in self.task["assets"]:
            receipt = read_json(self.assets / (asset["name"] + ".receipt.json"))
            expected = self.pins["asset_receipts"][asset["name"]]
            if receipt["asset"] != asset or canonical_hash(receipt["files"]) != expected["file_records_canonical_sha256"]:
                raise WorkflowFailure("input_mismatch", f"Prepared file inventory differs for {asset['name']}")
        return {"mode": "verified_cache" if self.offline else "prepare_and_verify",
                "assets": [asset["name"] for asset in self.task["assets"]]}

    def calculation_stage(self):
        from physics_agent.cli import run_task
        manifest, code = run_task(self.output / "task.json", self.output / "science", self.assets)
        self.science = Path(manifest["run_directory"])
        self.state["scientific_run_directory"] = str(self.science)
        self.state["worker_status"] = manifest["status"]
        self.state["worker_reference_validation"] = manifest["reference_validation"]
        if code == 124:
            raise WorkflowFailure("timed_out", "Scientific worker exceeded its frozen time limit", 124, "timed_out")
        if code == 130:
            raise WorkflowFailure("interrupted", "Scientific worker was interrupted", 130, "interrupted")
        if code not in (0, 3):
            raise WorkflowFailure("calculation_error", "Scientific worker failed; inspect its error.json and stderr.log")
        # A numerical result with reference disagreement is still graded independently.
        result = read_json(self.science / "result.json")
        checks = result.get("numerical_checks", [])
        if not checks or not all(item.get("passed") is True for item in checks):
            raise WorkflowFailure("calculation_error", "Worker did not pass its internal numerical checks")
        self.state["calculation_status"] = "completed"
        return {"run_directory": str(self.science.relative_to(self.output)), "worker_returncode": code}

    def native_stage(self):
        self.native = self.output / "native"
        self.state["native_directory"] = str(self.native)
        paths = [str(self.assets / "pdfsets"), *self.environment["dependencies"]["lhapdf"]["paths"]]
        env = {"NNPDF_PROFILE_PATH": str(self.science / "nnprofile.yaml"),
               "LHAPDF_DATA_PATH": os.pathsep.join(dict.fromkeys(paths)), "MPLBACKEND": "Agg"}
        # Same console entry point as the installed validphys command, same Python.
        command = [sys.executable, "-m", "validphys.scripts.main", self.science / "native-runcard.yaml",
                   "--no-net", "-o", self.native]
        code = self.command("native", command, 600, env)
        if code:
            self.state["native_execution_status"] = "failed"
            raise WorkflowFailure("native_execution_error", f"Native validphys exited with code {code}")
        required = ("input/runcard.yaml", "tables/dataset_chi2_table.csv", "figures/plot_chi2dist.png")
        if any(not (self.native / name).is_file() for name in required):
            self.state["native_execution_status"] = "failed"
            raise WorkflowFailure("missing_evidence", "Native CLI exited successfully but required outputs are missing")
        self.state["native_execution_status"] = "completed"
        return {"directory": "native", "required_files": list(required)}

    def acceptance_stage(self):
        # Detect accidental source changes during the run before invoking the grader.
        load_benchmark(self.repository, self.name)
        grade_path = self.output / "grade.json"
        command = [sys.executable, self.directory / "check.py", self.science,
                   "--native-dir", self.native, "--output", grade_path]
        code = self.command("acceptance", command, 120)
        if code not in (0, 1) or not grade_path.is_file():
            raise WorkflowFailure("validation_error", "Independent checker did not produce a readable grading result")
        try:
            grade = read_json(grade_path)
        except (OSError, ValueError) as exc:
            raise WorkflowFailure("validation_error", f"Unreadable grading evidence: {exc}") from exc
        self.state["grade_path"] = str(grade_path)
        if not isinstance(grade, dict):
            raise WorkflowFailure("validation_error", "Grading result must be a JSON object")
        checks = grade.get("checks", [])
        identity = (grade.get("benchmark_id") == self.name
                    and grade.get("run_directory") == str(self.science)
                    and grade.get("native_directory") == str(self.native)
                    and grade.get("evaluation_level") == "numerical_reproduction"
                    and grade.get("agent_autonomy_evaluation") == "not_performed")
        if (not identity or not isinstance(checks, list) or not checks
                or any(not isinstance(c, dict) or type(c.get("passed")) is not bool
                       or not isinstance(c.get("name"), str) for c in checks)):
            raise WorkflowFailure("validation_error", "Grading evidence is incomplete or refers to a different task/run")
        paper_checks = {c["name"]: c["passed"] for c in checks if c["name"].startswith("paper table: ")}
        wanted = {f"paper table: {name}" for name in self.contract["acceptance"]["published_values"]}
        paper_status = "not_assessed"
        if set(paper_checks) == wanted:
            paper_status = "passed" if all(paper_checks.values()) else "failed"
        self.state["reference_validation"] = paper_status
        self.state["metrics"] = grade.get("independently_recomputed_metrics", {})
        metrics = self.state["metrics"]
        if grade.get("status") == "passed" and (
            not isinstance(metrics, dict)
            or set(metrics) != set(self.contract["acceptance"]["published_values"])
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in metrics.values())
        ):
            raise WorkflowFailure("validation_error", "A passing grade must contain every finite numerical result")
        self.state["acceptance_checks"] = {"total": len(checks), "passed": sum(c["passed"] for c in checks)}
        passed = code == 0 and grade.get("status") == "passed" and all(c["passed"] for c in checks) and paper_status == "passed"
        self.state["independent_acceptance"] = "passed" if passed else "failed"
        if not passed:
            failed = [c["name"] for c in checks if not c["passed"]]
            category = "reference_mismatch" if paper_status == "failed" else "validation_error"
            raise WorkflowFailure(category, "Independent acceptance failed: " + "; ".join(failed), 3, "validation_failed")
        return {"grade": "grade.json", **self.state["acceptance_checks"]}

    def report_stage(self):
        state = self.state
        rows = [f"# {self.name}", "", f"Workflow outcome: **{self.outcome}**", "",
                state.get("scientific_question", "Task definition could not be validated."), "",
                "## Status", "", "| Check | Status |", "| --- | --- |"]
        for key in ("calculation_status", "native_execution_status", "independent_acceptance", "reference_validation", "agent_autonomy_evaluation"):
            rows.append(f"| {key} | {state[key]} |")
        rows += ["", "## Stages", "", "| Stage | Status |", "| --- | --- |"]
        rows += [f"| {s['name']} | {s['status']} |" for s in state["stages"] if s["name"] != "report"]
        if state.get("metrics"):
            rows += ["", "## Independently recomputed values", "",
                     "| Quantity | Computed | Reference | Absolute tolerance |", "| --- | ---: | ---: | ---: |"]
            for name, spec in state["required_values"].items():
                rows.append(f"| {name} | {state['metrics'].get(name, 'missing')} | {spec['value']} | {spec['atol']} |")
        if state["failure"]:
            rows += ["", "## Failure", "", f"Stage: {state['failure']['stage']}",
                     f"Category: {state['failure']['category']}", "",
                     state["failure"]["message"], "", state["failure"]["next_action"]]
        rows += ["", "## Evidence", "", "- [Workflow state and artifact index](workflow.json)",
                 "- [Events](events.jsonl)"]
        for key, label in (("scientific_run_directory", "Scientific run"), ("native_directory", "Native CLI output"), ("grade_path", "Independent grading")):
            if key in state and Path(state[key]).exists():
                relative = Path(state[key]).relative_to(self.output)
                rows.append(f"- [{label}]({relative})")
        rows += ["", "## Scope", "", state.get("claim_scope", "No scientific claim; input validation failed."),
                 "", "This is numerical workflow validation using released PDFs and theory tables. "
                 "The native CLI shares NNPDF's implementation. No PDF refit or autonomous-agent evaluation was performed.", "",
                 "Stage records support inspection; automatic resumption and checkpoint recovery are not implemented.", ""]
        (self.output / "report.md").write_text("\n".join(rows), encoding="utf-8")
        return {"report": "report.md"}

    def stage(self, name):
        record = next(item for item in self.state["stages"] if item["name"] == name)
        record.update(status="running", started_at=now())
        self.state["current_stage"] = name
        status_key = {"calculation": "calculation_status", "native": "native_execution_status",
                      "acceptance": "independent_acceptance"}.get(name)
        if status_key:
            self.state[status_key] = "running"
        event(self.output, name, status="running")
        self.save()
        try:
            record["outputs"] = getattr(self, name + "_stage")()
            record["status"] = "completed"
        except (Exception, KeyboardInterrupt) as exc:
            if not isinstance(exc, WorkflowFailure):
                category = "interrupted" if isinstance(exc, KeyboardInterrupt) else ("reporting_error" if name == "report" else "internal_error")
                exc = WorkflowFailure(category, f"{type(exc).__name__}: {exc}",
                                      130 if category == "interrupted" else 2,
                                      "interrupted" if category == "interrupted" else "failed")
            record["status"] = "failed"
            failure = {"stage": name, "category": exc.category, "message": str(exc),
                       "next_action": ADVICE[exc.category]}
            if self.state["failure"]:
                failure["previous_failure"] = self.state["failure"]
            self.state["failure"] = failure
            self.outcome, self.code = exc.status, exc.code
            if status_key:
                self.state[status_key] = exc.status if exc.status in {"timed_out", "interrupted"} else "failed"
        record["finished_at"] = now()
        event(self.output, name, status=record["status"])
        self.save()
        return record["status"] == "completed"

    def run(self):
        self.outcome = "passed"
        with handle_termination():
            for name in STAGES[:-1]:
                if not self.stage(name):
                    break
            for record in self.state["stages"][:-1]:
                if record["status"] == "pending":
                    record.update(status="skipped", reason="Earlier required stage failed")
            self.stage("report")
        self.state.update(status=self.outcome, returncode=self.code, finished_at=now(), current_stage=None)
        event(self.output, "workflow_finished", status=self.outcome, returncode=self.code)
        self.state["artifacts"] = files_record(
            [p for p in self.output.rglob("*") if p != self.output / "workflow.json"], self.output)
        self.save()
        return self.state, self.code


def run_benchmark(name, repository, runs, assets, **kwargs):
    return BenchmarkWorkflow(name, repository, runs, assets, **kwargs).run()
