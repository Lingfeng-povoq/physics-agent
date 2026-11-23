"""Resumption tests with explicitly synthetic scientific executors.

These exercise the real controller, fingerprints and checkpoint verification.
They do not count as numerical reproduction; real NNPDF runs are documented
separately in docs/resumable-workflow-validation.md.
"""

from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys

import pytest

from physics_agent.state.records import files_record, sha256, write_json
from physics_agent.workflows import recovery
from physics_agent.workflows.benchmark import BenchmarkWorkflow, read_json, resume_benchmark


ROOT = Path(__file__).resolve().parents[1]
NAME = "nnpdf-wplus-jet-v1"


@pytest.fixture
def make_workflow(tmp_path, monkeypatch):
    raw_runtime = {
        "python": "synthetic-python", "platform": "synthetic-platform",
        "packages": {"numpy": "synthetic-v1", "physics-agent": "synthetic-version"},
        "agent_sources": [{"path": p, "bytes": 1, "sha256": "synthetic-v1"} for p in recovery.SCIENTIFIC_SOURCES],
        "scientific_versions": {"nnpdf": "synthetic", "lhapdf": "synthetic"},
        "validphys_sources": [{"path": p, "bytes": 1, "sha256": "synthetic"} for p in recovery.VALIDPHYS_SOURCES],
        "lhapdf_configs": [],
    }

    def make(source=None, *, from_stage=None, change=None, native_failure=False, report_failure=False):
        recorded_runtime = deepcopy(raw_runtime)
        if change == "runtime":
            recorded_runtime["packages"]["numpy"] = "synthetic-v2"
        elif change == "code":
            recorded_runtime["agent_sources"][0]["sha256"] = "synthetic-v2"
        elif change == "project_version":
            recorded_runtime["packages"]["physics-agent"] = "synthetic-v2"
        assets = tmp_path / ("other-assets" if change == "assets" else "assets")
        workflow = BenchmarkWorkflow(NAME, ROOT, tmp_path / "runs", assets, offline=True,
                                     resume_source=recovery.read_source(source) if source else None,
                                     from_stage=from_stage)
        calls = []

        def environment():
            workflow.environment = {"dependencies": {"lhapdf": {"paths": []}}}
            workflow.runtime = recovery.numerical_runtime(recorded_runtime, [])
            return {"test_stub": True}

        def calculation():
            calls.append("calculation")
            workflow.science = workflow.output / "science/synthetic"
            workflow.science.mkdir(parents=True)
            write_json(workflow.science / "task.json", workflow.task)
            write_json(workflow.science / "result.json", {"numerical_checks": [{"passed": True}]})
            write_json(workflow.science / "environment.json", recorded_runtime)
            write_json(workflow.science / "dataset_inputs.json", {"files": []})
            (workflow.science / "native-runcard.yaml").write_text("Synthetic test only\n")
            write_json(workflow.science / "manifest.json", {
                "status": "completed", "returncode": 0, "reference_validation": "passed",
                "task_sha256": sha256(workflow.science / "task.json"),
                "assets_directory": str(workflow.assets),
                "artifacts": files_record(workflow.science.rglob("*"), workflow.science),
            })
            workflow.state.update(scientific_run_directory=str(workflow.science), calculation_status="completed")
            return {"test_stub": True}

        def command(stage, argv, timeout, env=None):
            calls.append(stage)
            if stage == "native":
                if native_failure:
                    return 17
                for name in ("input/runcard.yaml", "tables/dataset_chi2_table.csv", "figures/plot_chi2dist.png"):
                    path = workflow.native / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("Synthetic fixture; not numerical evidence.\n")
            elif stage == "acceptance":
                values = workflow.contract["acceptance"]["published_values"]
                write_json(workflow.output / "grade.json", {
                    "benchmark_id": NAME, "status": "passed", "run_directory": str(workflow.science),
                    "native_directory": str(workflow.native), "evaluation_level": "numerical_reproduction",
                    "agent_autonomy_evaluation": "not_performed",
                    "checks": [{"name": "paper table: " + key, "passed": True} for key in values],
                    "independently_recomputed_metrics": {key: item["value"] for key, item in values.items()},
                })
            else:
                raise AssertionError(f"Unexpected subprocess: {stage}")
            return 0

        def report():
            raise OSError("Injected report failure")

        monkeypatch.setattr(workflow, "environment_stage", environment)
        monkeypatch.setattr(workflow, "assets_stage", lambda: {"test_stub": True})
        monkeypatch.setattr(workflow, "calculation_stage", calculation)
        monkeypatch.setattr(workflow, "command", command)
        if report_failure:
            monkeypatch.setattr(workflow, "report_stage", report)
        return workflow, calls

    return make


def modes(state):
    return {s["name"]: s.get("execution") for s in state["stages"] if s["name"] in recovery.REUSABLE}


def test_resume_after_native_failure_reuses_only_calculation(make_workflow):
    first, _ = make_workflow(native_failure=True)
    state, code = first.run()
    assert code == 2 and state["failure"]["stage"] == "native"
    original = files_record(first.output.rglob("*"), first.output)
    second, calls = make_workflow(first.output)
    resumed, code = second.run()
    assert code == 0 and calls == ["native", "acceptance"]
    assert modes(resumed) == {"calculation": "reused", "native": "executed", "acceptance": "executed"}
    assert second.science == first.science and second.native != first.native
    assert files_record(first.output.rglob("*"), first.output) == original


def test_resume_after_report_failure_needs_no_scientific_subprocess(make_workflow):
    first, _ = make_workflow(report_failure=True)
    state, code = first.run()
    assert code == 2 and state["independent_acceptance"] == "passed"
    original = files_record(first.output.rglob("*"), first.output)
    second, calls = make_workflow(first.output)
    resumed, code = second.run()
    assert code == 0 and calls == []
    assert set(modes(resumed).values()) == {"reused"}
    assert (second.output / "report.md").is_file()
    assert (second.output / "grade.json").read_bytes() == (first.output / "grade.json").read_bytes()
    grade = read_json(second.output / "grade.json")
    assert grade["run_directory"] == str(first.science) and grade["native_directory"] == str(first.native)
    assert resumed["agent_autonomy_evaluation"] == "not_performed"
    assert files_record(first.output.rglob("*"), first.output) == original


@pytest.mark.parametrize("change", ["runtime", "code", "assets"])
def test_changed_numerical_inputs_invalidate_calculation_and_dependants(make_workflow, change):
    first, _ = make_workflow()
    assert first.run()[1] == 0
    second, calls = make_workflow(first.output, change=change)
    state, code = second.run()
    assert code == 0 and calls == ["calculation", "native", "acceptance"]
    assert set(modes(state).values()) == {"executed"}
    assert "Changed inputs:" in state["resume"]["decisions"][0]["reason"]


def test_orchestration_version_alone_does_not_invalidate_numerics(make_workflow):
    first, _ = make_workflow()
    first.run()
    second, calls = make_workflow(first.output, change="project_version")
    assert second.run()[1] == 0 and calls == []


@pytest.mark.parametrize("stage,expected", [
    ("calculation", ["calculation", "native", "acceptance"]),
    ("native", ["native", "acceptance"]), ("acceptance", ["acceptance"]),
])
def test_changed_or_missing_evidence_reruns_producer_and_dependants(make_workflow, stage, expected):
    first, _ = make_workflow()
    first.run()
    if stage == "calculation":
        (first.science / "result.json").write_text("Changed after completion\n")
    elif stage == "native":
        (first.native / "figures/plot_chi2dist.png").unlink()
    else:
        with (first.output / "grade.json").open("a") as stream:
            stream.write("\n")
    second, calls = make_workflow(first.output)
    state, code = second.run()
    assert code == 0 and calls == expected
    assert "Evidence missing or changed" in next(d for d in state["resume"]["decisions"] if d["stage"] == stage)["reason"]


@pytest.mark.parametrize("stage,expected", [
    ("calculation", ["calculation", "native", "acceptance"]), ("native", ["native", "acceptance"]),
    ("acceptance", ["acceptance"]), ("report", []),
])
def test_explicit_restart_stage_preserves_valid_earlier_stages(make_workflow, stage, expected):
    first, _ = make_workflow()
    first.run()
    second, calls = make_workflow(first.output, from_stage=stage)
    assert second.run()[1] == 0 and calls == expected


def test_checkpoint_survives_stale_top_level_running_record(make_workflow):
    first, _ = make_workflow(native_failure=True)
    first.run()
    state = read_json(first.output / "workflow.json")
    state.update(status="running", owner=None, current_stage="calculation")
    next(s for s in state["stages"] if s["name"] == "calculation")["status"] = "running"
    write_json(first.output / "workflow.json", state)
    second, calls = make_workflow(first.output)
    assert second.run()[1] == 0 and calls == ["native", "acceptance"]


def test_failed_grade_cannot_be_reused_even_with_a_matching_inventory(make_workflow):
    first, _ = make_workflow()
    first.run()
    path = first.output / "grade.json"
    grade = read_json(path)
    grade["checks"][0]["passed"] = False
    write_json(path, grade)
    cp_path = first.output / "checkpoints/acceptance.json"
    cp = read_json(cp_path)
    cp["evidence"] = recovery.evidence(first.output, [path])
    write_json(cp_path, cp)
    state_path = first.output / "workflow.json"
    state = read_json(state_path)
    next(s for s in state["stages"] if s["name"] == "acceptance")["checkpoint_sha256"] = sha256(cp_path)
    write_json(state_path, state)
    second, calls = make_workflow(first.output)
    state, code = second.run()
    assert code == 0 and calls == ["acceptance"]
    assert modes(state)["acceptance"] == "executed"


def test_active_source_lock_blocks_resume_before_creating_attempt(make_workflow):
    first, _ = make_workflow()
    first.run()
    before = set(first.output.parent.iterdir())
    with recovery.workflow_lock(first.output):
        with pytest.raises(ValueError, match="still active"):
            resume_benchmark(first.output, ROOT)
    assert set(first.output.parent.iterdir()) == before


def test_live_orphan_child_blocks_resume(make_workflow):
    first, _ = make_workflow()
    first.run()
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"]) as child:
        try:
            folder = first.output / "stages/native"
            folder.mkdir(parents=True)
            write_json(folder / "command.json", {"process_identity": recovery.process_identity(child.pid)})
            with pytest.raises(ValueError, match="child is still active"):
                recovery.read_source(first.output)
        finally:
            child.terminate()
            child.wait(timeout=5)


def test_reused_pid_is_not_mistaken_for_an_active_worker():
    record = recovery.process_identity(os.getpid())
    assert recovery.identity_is_live(record)
    record["start_ticks"] = str(int(record["start_ticks"]) - 1)
    assert not recovery.identity_is_live(record)
