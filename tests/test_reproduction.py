"""Failure gates and scientific conventions; numerical integration uses the real examples."""

import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

from physics_agent import cli
from physics_agent.state.records import sha256, write_json
from physics_agent.tools.assets import prepare_assets, verify_assets
from physics_agent.tools.nnpdf import dataset_arguments
from physics_agent.validation.contracts import TaskError, compare_reference, load_task, validate_task


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def task():
    return load_task(ROOT / "configs/nnpdf40-vs31.json")


@pytest.mark.parametrize("key,value", [("Q_GeV", True), ("Q_GeV", -100), ("Q_GeV", float("nan")), ("flavours", [2,2])])
def test_invalid_physical_inputs_fail_before_execution(task, key, value):
    task["inputs"][key] = value
    with pytest.raises(TaskError):
        validate_task(task)


def test_unimplemented_fit_is_not_accepted(task):
    task["backend"] = "n3fit"
    with pytest.raises(TaskError, match="no automatic fit"):
        validate_task(task)


def test_reference_mismatch_or_missing_quantity_never_passes():
    expected = {"chi2": {"value":21.33, "atol":.005}}
    assert compare_reference({"chi2":21.334}, expected)["status"] == "passed"
    assert compare_reference({"chi2":21.34}, expected)["status"] == "failed"
    assert compare_reference({}, expected)["status"] == "failed"
    assert compare_reference({"chi2":float("nan")}, expected)["status"] == "failed"
    assert compare_reference({}, {})["status"] == "not_assessed"


def test_no_cuts_translation_replaces_defaults_explicitly():
    inputs = load_task(ROOT / "configs/atlas-wplus-jet.json")["inputs"]
    original = copy.deepcopy(inputs)
    args = dataset_arguments(inputs)
    assert args["use_cuts"] == "internal"
    assert args["filter_rules"] == [{"dataset":"ATLAS_WJ_8TEV_WP-PT", "rule":"True", "reason":"Explicit all-point mask for the requested nocuts policy"}]
    assert inputs == original


def small_archive(tmp_path, unsafe=False):
    archive = tmp_path / "theory_1.tgz"
    with tarfile.open(archive, "w:gz") as bundle:
        directory = tarfile.TarInfo("theory_1/compound")
        directory.type = tarfile.DIRTYPE
        bundle.addfile(directory)
        name = "../escape.dat" if unsafe else "theory_1/fastkernel/FK_TARGET.dat"
        member = tarfile.TarInfo(name)
        data = b"known grid bytes"
        member.size = len(data)
        bundle.addfile(member, io.BytesIO(data))
    return {"name":archive.name,"url":"https://example.invalid/theory_1.tgz", "sha256":sha256(archive),
            "destination":"nnpdf/theories", "archive_root":"theory_1", "select":"TARGET", "max_bytes":10000,"max_expanded_bytes":10000}


def test_selected_theory_keeps_structural_directories_and_detects_tampering(tmp_path):
    task = {"assets":[small_archive(tmp_path)]}
    prepare_assets(task, tmp_path)
    # This empty directory controls the native legacy/PineAPPL format dispatch.
    assert (tmp_path / "nnpdf/theories/theory_1/compound").is_dir()
    verify_assets(task, tmp_path)
    (tmp_path / "nnpdf/theories/theory_1/fastkernel/FK_TARGET.dat").write_text("modified")
    with pytest.raises(ValueError, match="modified"):
        verify_assets(task, tmp_path)


def test_archive_traversal_rejected_even_outside_selected_subset(tmp_path):
    task = {"assets":[small_archive(tmp_path, unsafe=True)]}
    with pytest.raises(ValueError, match="Unsafe archive"):
        prepare_assets(task, tmp_path)


def test_cached_archive_hash_mismatch_preserves_existing_file(tmp_path):
    asset = small_archive(tmp_path)
    path = tmp_path / asset["name"]
    path.write_bytes(b"different version")
    with pytest.raises(ValueError, match="checksum mismatch"):
        prepare_assets({"assets":[asset]}, tmp_path)
    assert path.read_bytes() == b"different version"


def test_missing_assets_produce_failed_manifest(task, tmp_path):
    path = tmp_path / "task.json"
    write_json(path, task)
    manifest, code = cli.run_task(path, tmp_path / "runs", tmp_path / "assets")
    assert code != 0
    assert manifest["status"] == "failed"
    assert manifest["reference_validation"] == "not_assessed"
    assert (Path(manifest["run_directory"]) / "error.json").is_file()


def test_timeout_kills_worker_and_does_not_claim_completion(task, tmp_path, monkeypatch):
    task["execution"]["timeout_seconds"] = 1
    path = tmp_path / "task.json"
    write_json(path, task)
    original_popen = subprocess.Popen
    processes = []

    def slow_worker(command, **kwargs):
        process = original_popen([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(cli.subprocess, "Popen", slow_worker)
    manifest, code = cli.run_task(path, tmp_path / "runs", tmp_path / "assets")
    assert code == 124
    assert manifest["status"] == "timed_out"
    assert manifest["reference_validation"] == "not_assessed"
    assert processes[0].poll() is not None
    assert not (Path(manifest["run_directory"]) / "result.json").exists()
