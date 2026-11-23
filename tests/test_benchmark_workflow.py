"""Control-flow tests; synthetic external results here are not physics evidence."""

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import pytest

from physics_agent import cli
from physics_agent.state.records import write_json
from physics_agent.workflows.benchmark import BenchmarkWorkflow, read_json


ROOT = Path(__file__).resolve().parents[1]
NAME = "nnpdf-wplus-jet-v1"


@pytest.mark.parametrize("changed", ["task", "checker"])
def test_frozen_input_change_stops_before_external_work(tmp_path, changed):
    repository = tmp_path / "repository"
    shutil.copytree(ROOT / "benchmarks", repository / "benchmarks")
    shutil.copytree(ROOT / "configs", repository / "configs")
    if changed == "task":
        path = repository / "configs/atlas-wplus-jet.json"
        task = read_json(path)
        task["inputs"]["theoryid"] = 201
        write_json(path, task)
    else:
        path = repository / "benchmarks" / NAME / "check.py"
        path.write_text(path.read_text() + "\n# changed\n")
    workflow = BenchmarkWorkflow(NAME, repository, tmp_path / "runs", tmp_path / "assets")
    state, code = workflow.run()
    assert code == 2 and state["status"] == "failed"
    assert state["failure"]["category"] == "input_mismatch"
    assert state["failure"]["stage"] == "task"
    assert not (workflow.output / "stages").exists()
    assert state["stages"][-1]["status"] == "completed"
    assert "input_mismatch" in (workflow.output / "report.md").read_text()


@pytest.fixture
def controlled_workflow(tmp_path, monkeypatch):
    """Keep the real controller and frozen contract; stub expensive executors."""
    workflow = BenchmarkWorkflow(NAME, ROOT, tmp_path / "runs", tmp_path / "assets", offline=True)
    calls = []

    def environment():
        workflow.environment = {"dependencies": {"lhapdf": {"paths": []}}}
        return {"test_stub": True}

    def calculation():
        workflow.science = workflow.output / "science/synthetic-test"
        workflow.science.mkdir(parents=True)
        workflow.state.update(calculation_status="completed", scientific_run_directory=str(workflow.science))
        return {"test_stub": True}

    def command(stage, argv, timeout, env=None):
        calls.append(stage)
        if stage == "native":
            for name in ("input/runcard.yaml", "tables/dataset_chi2_table.csv", "figures/plot_chi2dist.png"):
                path = workflow.native / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("Synthetic fixture, not numerical evidence.\n")
        elif stage == "acceptance":
            values = workflow.contract["acceptance"]["published_values"]
            write_json(workflow.output / "grade.json", {
                "benchmark_id": NAME, "status": "passed",
                "run_directory": str(workflow.science), "native_directory": str(workflow.native),
                "evaluation_level": "numerical_reproduction", "agent_autonomy_evaluation": "not_performed",
                "checks": [{"name": "paper table: " + name, "passed": True} for name in values],
                "independently_recomputed_metrics": {name: spec["value"] for name, spec in values.items()},
            })
        else:
            raise AssertionError(f"Unexpected subprocess: {stage}")
        return 0

    monkeypatch.setattr(workflow, "environment_stage", environment)
    monkeypatch.setattr(workflow, "assets_stage", lambda: {"test_stub": True})
    monkeypatch.setattr(workflow, "calculation_stage", calculation)
    monkeypatch.setattr(workflow, "command", command)
    # These control-flow fixtures contain no scientific evidence to checkpoint.
    monkeypatch.setattr(workflow, "save_checkpoint", lambda name: None)
    return workflow, calls


def test_controller_completes_all_required_stages(controlled_workflow):
    workflow, calls = controlled_workflow
    state, code = workflow.run()
    assert code == 0 and state["status"] == "passed"
    assert all(stage["status"] == "completed" for stage in state["stages"])
    assert calls == ["native", "acceptance"]
    assert state["agent_autonomy_evaluation"] == "not_performed"
    assert "report.md" in {item["path"] for item in state["artifacts"]}
    assert read_json(workflow.output / "workflow.json")["status"] == "passed"


def test_zero_native_exit_without_outputs_cannot_reach_grader(controlled_workflow, monkeypatch):
    workflow, calls = controlled_workflow

    def empty_success(stage, argv, timeout, env=None):
        calls.append(stage)
        return 0

    monkeypatch.setattr(workflow, "command", empty_success)
    state, code = workflow.run()
    assert code == 2 and state["status"] == "failed"
    assert state["failure"]["category"] == "missing_evidence"
    assert state["native_execution_status"] == "failed"
    assert state["independent_acceptance"] == "not_assessed"
    assert calls == ["native"]


@pytest.mark.parametrize("defect", ["missing", "wrong_run", "failed_check", "paper_mismatch", "missing_metrics", "invalid_json"])
def test_incomplete_or_failed_grade_never_becomes_pass(controlled_workflow, monkeypatch, defect):
    workflow, _ = controlled_workflow
    original = workflow.command

    def bad_grade(stage, argv, timeout, env=None):
        code = original(stage, argv, timeout, env)
        if stage == "acceptance":
            path = workflow.output / "grade.json"
            grade = read_json(path)
            if defect == "missing":
                path.unlink()
            elif defect == "invalid_json":
                path.write_text("not JSON")
            else:
                if defect == "wrong_run":
                    grade["run_directory"] = str(workflow.output / "another-run")
                elif defect == "failed_check":
                    grade["checks"].append({"name": "some numerical check", "passed": False})
                elif defect == "paper_mismatch":
                    grade["checks"][0]["passed"] = False
                else:
                    grade.pop("independently_recomputed_metrics")
                write_json(path, grade)
        return code  # Deliberately retain zero exit and misleading 'passed'.

    monkeypatch.setattr(workflow, "command", bad_grade)
    state, code = workflow.run()
    assert code != 0 and state["status"] != "passed"
    assert state["failure"]["stage"] == "acceptance"
    assert state["independent_acceptance"] == "failed"
    assert state["stages"][-1]["status"] == "completed"
    assert "Failure" in (workflow.output / "report.md").read_text()
    if defect == "paper_mismatch":
        assert state["failure"]["category"] == "reference_mismatch"
        assert state["reference_validation"] == "failed"
        assert code == 3


def test_report_failure_prevents_overall_pass(controlled_workflow, monkeypatch):
    workflow, _ = controlled_workflow

    def fail_report():
        raise OSError("Simulated output failure")

    monkeypatch.setattr(workflow, "report_stage", fail_report)
    state, code = workflow.run()
    assert state["independent_acceptance"] == "passed"
    assert state["status"] == "failed" and code == 2
    assert state["failure"]["category"] == "reporting_error"
    assert state["stages"][-1]["status"] == "failed"


@pytest.mark.parametrize("mode", ["timeout", "interrupt"])
def test_native_stop_records_failure_and_kills_remaining_child(controlled_workflow, monkeypatch, mode):
    workflow, _ = controlled_workflow
    # Exercise real subprocesses in the native stage. A descendant ignores TERM
    # while its parent exits; the whole managed group must still be stopped.
    original_command = BenchmarkWorkflow.command.__get__(workflow)
    pidfile = workflow.output / "descendant.pid"
    child = ("import os,signal,time; from pathlib import Path; "
             "signal.signal(signal.SIGTERM,signal.SIG_IGN); "
             f"Path({str(pidfile)!r}).write_text(str(os.getpid())); time.sleep(30)")
    parent = ("import subprocess,sys,time; "
              f"subprocess.Popen([sys.executable,'-c',{child!r}]); time.sleep(30)")

    def execute(stage, argv, timeout, env=None):
        assert stage == "native"
        return original_command(stage, [sys.executable, "-c", parent], 1)

    monkeypatch.setattr(workflow, "command", execute)
    if mode == "interrupt":
        original_wait = subprocess.Popen.wait
        injected = False

        def interrupt_wait(process, timeout=None):
            nonlocal injected
            if timeout == 1 and not injected:
                deadline = time.monotonic() + 3
                while not pidfile.exists() and time.monotonic() < deadline:
                    time.sleep(.01)
                injected = True
                raise KeyboardInterrupt("Simulated Ctrl-C")
            return original_wait(process, timeout=timeout)

        monkeypatch.setattr(subprocess.Popen, "wait", interrupt_wait)
    state, code = workflow.run()
    expected = "timed_out" if mode == "timeout" else "interrupted"
    assert code == (124 if mode == "timeout" else 130)
    assert state["status"] == state["native_execution_status"] == expected
    assert state["independent_acceptance"] == "not_assessed"
    assert read_json(workflow.output / "stages/native/command.json")["stopped"] is True
    assert pidfile.exists()
    child_pid = int(pidfile.read_text())
    process_state = Path(f"/proc/{child_pid}/stat")
    deadline = time.monotonic() + 3
    while process_state.exists() and process_state.read_text().split(") ")[1][0] != "Z" and time.monotonic() < deadline:
        time.sleep(.01)
    # Orphans can briefly remain as non-running zombies until the OS reaps them.
    stopped = not process_state.exists() or process_state.read_text().split(") ")[1][0] == "Z"
    if not stopped:
        os.kill(child_pid, signal.SIGKILL)
    assert stopped


def test_offline_prepare_never_calls_download_or_extraction(tmp_path, monkeypatch, capsys):
    seen = []

    def unexpected(*args, **kwargs):
        raise AssertionError("Offline preparation called the download/extraction path")

    def verified(task, assets):
        seen.append(assets)
        return [{"asset": {"name": "verified-test-input"}}]

    monkeypatch.setattr(cli, "prepare_assets", unexpected)
    monkeypatch.setattr(cli, "verify_assets", verified)
    code = cli.main(["prepare", str(ROOT / "configs/atlas-wplus-jet.json"),
                     "--assets-dir", str(tmp_path), "--offline"])
    assert code == 0 and seen == [tmp_path]
    assert json.loads(capsys.readouterr().out)["assets"] == ["verified-test-input"]
