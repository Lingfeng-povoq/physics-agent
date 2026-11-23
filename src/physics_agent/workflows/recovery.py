"""Content-based checkpoints for the local frozen benchmark.

Checkpoints refer to immutable evidence directories; they are not training
checkpoints. No scientific calculation or acceptance rule lives here.
"""

from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import socket

from physics_agent.state.records import environment, files_record, sha256


REUSABLE = ("calculation", "native", "acceptance")
SCIENTIFIC_SOURCES = (
    "tools/nnpdf.py", "tools/assets.py", "validation/contracts.py",
    "workflows/reproduce.py", "state/records.py",
)
VALIDPHYS_SOURCES = ("api.py", "core.py", "pdfgrids.py", "convolution.py", "covmats.py", "results.py")
# Only this published controller has a supported legacy native-stage identity.
LEGACY_CONTROLLER_SHA256 = "3dfc651b5cf603ba4602be80b89a65f229649ced03b87b17e5ccbc59e33aec98"
LEGACY_NATIVE_SHA256 = "d940cc1c8e12b5d759755383d243dacb925fc466606eded11aa07d06d2f6de19"


def read_json(path):
    def reject(value):
        raise ValueError(f"Non-finite JSON constant: {value}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject)


def canonical_hash(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def select_records(records, names):
    by_name = {record["path"]: record for record in records}
    return [by_name[name] for name in sorted(names)]


def numerical_runtime(record, dataset_files):
    """Common fingerprint coverage for v0.3 evidence and new runs.

    Exclude this project's distribution version: orchestration-only releases
    do not change numerical outputs. Hash its numerical source files instead.
    Installed dependency versions remain conservative (including test tools).
    """
    packages = {re.sub(r"[-_.]+", "-", name).lower(): version
                for name, version in record["packages"].items()}
    packages.pop("physics-agent", None)
    return {
        "python": record["python"], "platform": record["platform"], "packages": packages,
        "agent_sources": select_records(record["agent_sources"], SCIENTIFIC_SOURCES),
        "scientific_versions": record["scientific_versions"],
        "validphys_sources": select_records(record["validphys_sources"], VALIDPHYS_SOURCES),
        "lhapdf_configs": record["lhapdf_configs"],
        "dataset_files": sorted(dataset_files, key=lambda item: item["path"]),
    }


def capture_runtime(task):
    """Called in the doctor subprocess, with the same LHAPDF search path."""
    import lhapdf
    import importlib.metadata as metadata

    record = environment()
    record["scientific_versions"] = {"nnpdf": metadata.version("nnpdf"), "lhapdf": lhapdf.version()}
    vp = Path(importlib.util.find_spec("validphys").origin).parent
    data = Path(importlib.util.find_spec("nnpdf_data").origin).parent
    record["validphys_sources"] = files_record([vp / name for name in VALIDPHYS_SOURCES], vp)
    configs = [Path(p) / "lhapdf.conf" for p in lhapdf.paths() if (Path(p) / "lhapdf.conf").is_file()]
    record["lhapdf_configs"] = [
        {"directory": str(p.parent), **files_record([p], p.parent)[0]} for p in configs
    ]
    family = task["inputs"]["dataset_input"]["dataset"].rsplit("_", 1)[0]
    directory = data / "commondata" / family
    card = data / "theory_cards" / f"{task['inputs']['theoryid']}.yaml"
    if not directory.is_dir() or not card.is_file():
        raise ValueError("Cannot fingerprint the installed dataset and theory card")
    return numerical_runtime(record, files_record([card, *directory.rglob("*.yaml")], data))


def evidence(root, paths=None):
    root = Path(root).resolve()
    return {"root": str(root), "scope": "tree" if paths is None else "files",
            "files": files_record(root.rglob("*") if paths is None else paths, root)}


def verify_evidence(value):
    """Missing/changed files invalidate reuse; presence alone never permits it."""
    root = Path(value["root"])
    if not root.is_absolute() or not root.is_dir():
        raise ValueError("Evidence directory is unavailable")
    records = value["files"]
    if not isinstance(records, list) or not records:
        raise ValueError("Empty evidence inventory")
    seen = set()
    for item in records:
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts or str(relative) in seen:
            raise ValueError("Invalid or duplicate evidence path")
        seen.add(str(relative))
        path = root / relative
        if (not path.is_file() or path.stat().st_size != item["bytes"]
                or sha256(path) != item["sha256"]):
            raise ValueError(f"Evidence missing or changed: {path}")
    if value["scope"] == "tree":
        actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
        if actual != seen:
            raise ValueError("Evidence file inventory changed")
    elif value["scope"] != "files":
        raise ValueError("Unknown evidence scope")


def calculation_identity(task_hash, contract_hash, pins_hash, assets, runtime):
    return {"task_sha256": task_hash, "contract_sha256": contract_hash,
            "input_pins_sha256": pins_hash, "assets_directory": str(assets), "runtime": runtime}


def native_identity(calculation, native_code):
    return {"calculation_fingerprint": calculation["fingerprint"],
            "calculation_evidence": canonical_hash(calculation["evidence"]),
            "native_code_sha256": native_code}


def acceptance_identity(calculation, native, checker_hash):
    return {"calculation_fingerprint": calculation["fingerprint"],
            "calculation_evidence": canonical_hash(calculation["evidence"]),
            "native_fingerprint": native["fingerprint"],
            "native_evidence": canonical_hash(native["evidence"]), "checker_sha256": checker_hash}


def checkpoint(stage, benchmark, identity, artifacts, values):
    return {"schema_version": 1, "stage": stage, "benchmark_id": benchmark,
            "identity": identity, "fingerprint": canonical_hash(identity),
            "evidence": artifacts, "state": values}


def changed_fields(before, after, prefix=""):
    """Short explanations for a rerun, not a second provenance database."""
    if isinstance(before, dict) and isinstance(after, dict):
        result = []
        for key in sorted(before.keys() | after.keys()):
            name = f"{prefix}.{key}" if prefix else key
            if key not in before or key not in after:
                result.append(name)
            else:
                result.extend(changed_fields(before[key], after[key], name))
        return result
    return [] if before == after else [prefix]


def validate_science(directory, task_hash, assets):
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    if (manifest["status"] not in {"completed", "validation_failed"}
            or manifest["returncode"] not in {0, 3}
            or Path(manifest["assets_directory"]).resolve() != Path(assets).resolve()
            or canonical_hash(read_json(directory / "task.json")) != task_hash):
        raise ValueError("Scientific manifest does not describe a completed matching calculation")
    verify_evidence({"root": str(directory), "scope": "files", "files": manifest["artifacts"]})
    if sha256(directory / "task.json") != manifest["task_sha256"]:
        raise ValueError("Scientific task snapshot changed")
    checks = read_json(directory / "result.json").get("numerical_checks", [])
    if not checks or not all(item.get("passed") is True for item in checks):
        raise ValueError("Scientific numerical checks did not pass")
    return {"scientific_run_directory": str(directory), "calculation_status": "completed",
            "worker_status": manifest["status"], "worker_reference_validation": manifest["reference_validation"]}


def calculation_runtime(directory):
    directory = Path(directory)
    return numerical_runtime(read_json(directory / "environment.json"),
                             read_json(directory / "dataset_inputs.json")["files"])


def legacy_checkpoint(source, stage, parents):
    """Read v0.3 provenance without writing into the original attempt."""
    root, state = source["directory"], source["state"]
    record = next(item for item in state["stages"] if item["name"] == stage)
    if record["status"] != "completed":
        raise ValueError("Previous stage did not complete")
    science = Path(state["scientific_run_directory"])
    task_hash = canonical_hash(read_json(root / "task.json"))
    if stage == "calculation":
        values = validate_science(science, task_hash, state["assets_directory"])
        runtime = calculation_runtime(science)
        identity = calculation_identity(task_hash, sha256(root / "benchmark_snapshot/contract.json"),
                                        sha256(root / "benchmark_snapshot/input-pins.json"),
                                        state["assets_directory"], runtime)
        artifacts = evidence(science)
        # The worker manifest is the durable completion boundary, even if the
        # controller stopped before writing its final global artifact inventory.
    else:
        indexed = {item["path"]: item for item in state["artifacts"]}
        command_name = f"stages/{stage}/command.json"
        verify_evidence({"root": str(root), "scope": "files", "files": [indexed[command_name]]})
        if read_json(root / command_name)["returncode"] != 0:
            raise ValueError("Legacy external command did not complete successfully")
        if stage == "native":
            sources = {item["path"]: item["sha256"] for item in read_json(root / "workflow_sources.json")}
            if sources["workflows/benchmark.py"] != LEGACY_CONTROLLER_SHA256:
                raise ValueError("Legacy native implementation has no supported fingerprint")
            native = Path(state["native_directory"])
            artifacts = evidence(native)
            selected = [indexed[str((native / item["path"]).relative_to(root))] for item in artifacts["files"]]
            verify_evidence({"root": str(root), "scope": "files", "files": selected})
            identity = native_identity(parents["calculation"], LEGACY_NATIVE_SHA256)
            values = {"native_directory": str(native), "native_execution_status": "completed"}
        else:
            grade = Path(state["grade_path"])
            verify_evidence({"root": str(root), "scope": "files",
                             "files": [indexed[str(grade.relative_to(root))]]})
            identity = acceptance_identity(parents["calculation"], parents["native"],
                                           sha256(root / "benchmark_snapshot/check.py"))
            artifacts = evidence(grade.parent, [grade])
            values = {"grade_path": str(grade)}
    return checkpoint(stage, state["benchmark_id"], identity, artifacts, values)


def process_identity(pid):
    """Linux/WSL identity avoids confusing a reused PID with an old worker."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
        return {"pid": pid, "host": socket.gethostname(),
                "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                "start_ticks": stat[19], "process_state": stat[0]}
    except (OSError, ValueError, IndexError):
        return None


def identity_is_live(record):
    if not record:
        return False
    actual = process_identity(record["pid"])
    return (actual is not None and actual["process_state"] != "Z"
            and all(actual[key] == record[key] for key in ("pid", "host", "boot_id", "start_ticks")))


@contextmanager
def workflow_lock(directory, *, shared=False):
    import fcntl

    path = Path(directory) / "workflow.lock"
    # A legacy attempt has no lock. Never create a file in the source attempt.
    if shared and not path.exists():
        yield
        return
    with path.open("rb" if shared else "a+b") as stream:
        try:
            fcntl.flock(stream, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Source workflow is still active; resume after it stops") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def read_source(directory):
    root = Path(directory).resolve()
    state = read_json(root / "workflow.json")
    if (state.get("kind") != "benchmark_workflow" or state.get("schema_version") not in {1, 2}
            or state.get("workflow_directory") != str(root)):
        raise ValueError("Resume requires an original, unmoved benchmark workflow directory")
    if identity_is_live(state.get("owner")) and state["status"] == "running":
        raise ValueError("Source workflow process is still active")
    for path in [*root.glob("stages/*/command.json"), *root.glob("science/*/manifest.json")]:
        record = read_json(path)
        if "finished_at" not in record and identity_is_live(record.get("process_identity")):
            raise ValueError("A source workflow child is still active; wait for it to stop")
    if state["status"] == "running" and state["schema_version"] == 1:
        raise ValueError("An unfinished v0.3 record has no reliable owner identity; use benchmark for a fresh attempt")
    return {"directory": root, "state": state, "sha256": sha256(root / "workflow.json")}
