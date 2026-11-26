"""Evidence-binding tests use no external worker."""

from hashlib import sha256
import json

import pytest

from physics_agent.validation.pilot_grading import _replay_status, _trace_check
from physics_agent.validation.pilot_replay import stage_sources, verify_public


def save(path, data):
    path.write_text(json.dumps(data))
    return sha256(path.read_bytes()).hexdigest()


def test_public_manifest_binds_input_and_instruction(tmp_path):
    sources = tmp_path / "inputs"
    sources.mkdir()
    payload = sources / "file.json"
    digest = save(payload, {"value": 2})
    (tmp_path / "INPUT-SHA256").write_text(f"{digest}  inputs/file.json\n")
    for name in ("PROMPT.md", "OUTPUT.md", "PRECISION.json"):
        (tmp_path / name).write_text(name)
    names = ("INPUT-SHA256", "PROMPT.md", "OUTPUT.md", "PRECISION.json")
    layout = tmp_path / "PUBLIC-SHA256"
    layout.write_text("".join(f"{sha256((tmp_path/n).read_bytes()).hexdigest()}  {n}\n" for n in names))
    assert verify_public(tmp_path) == sha256(layout.read_bytes()).hexdigest()
    (tmp_path / "OUTPUT.md").write_text("altered")
    with pytest.raises(ValueError, match="invalid public specification"):
        verify_public(tmp_path)


def test_replay_cannot_mount_old_values(tmp_path):
    snapshot = tmp_path / "submission"
    snapshot.mkdir()
    src = snapshot / "reproduce.sh"
    src.write_text("true")
    original = snapshot / "values.json"
    v = save(original, {"observed": 7.2})
    h = sha256(src.read_bytes()).hexdigest()
    declaration = {"reproduce.sh": h, "values.json": v}
    record = snapshot / "submission.json"
    save(record, {"runner_files": ["reproduce.sh", "values.json"]})
    with pytest.raises(ValueError, match="saved result"):
        stage_sources(snapshot, tmp_path / "staged", declaration)


def test_replay_evidence_rejects_later_changes(tmp_path):
    original = tmp_path / "original"
    saved = tmp_path / "saved"
    actual = saved / "output"
    original.mkdir()
    saved.mkdir()
    actual.mkdir()
    hashes = {}
    for name in ("values.json", "trace.json"):
        save(original / name, {"ok": True})
        hashes[name] = save(actual / name, {"ok": True})
    log = save(saved / "worker.log", {"messages": 0})
    save(saved / "replay.json", {"submission_sha256": "original", "status": "passed",
                                "worker": {"exit_status": 0, "log_sha256": log},
                                "public_manifest_sha256": "manifest",
                                "output_sha256": hashes})
    assert _replay_status(saved, original, "original", "manifest")[0] == "passed"
    save(actual / "values.json", {"ok": False})
    assert _replay_status(saved, original, "original", "manifest")[0] == "failed"
    assert _trace_check({"kind":"numeric","path":["ok"],"values_path":["ref"]}, original, {}) == {
        "status": "missing"}
