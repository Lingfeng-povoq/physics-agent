from hashlib import sha256
import json

import pytest

from physics_agent.validation.submission_score import score_submission


def write(path, obj):
    path.write_text(json.dumps(obj))
    return sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def scenario(tmp_path):
    frozen = tmp_path / "contract.json"
    submission = tmp_path / "submission.json"
    receipt = tmp_path / "receipt.json"
    data = tmp_path / "rows.json"
    data.write_text('{"numbers": [1.5,2.0]}')
    checks = [
        {"id": "axis", "category": "scientific_definition", "kind": "equals",
         "path": ["axis"], "expected": [10, 20], "required": True},
        {"id": "values", "category": "numeric_statistics", "kind": "numeric",
         "path": ["y"], "expected": [1.5, 2.0], "required": True, "atol": .01, "rtol": 0},
        {"id": "scope", "category": "claim_consistency", "kind": "equals",
         "path": ["supports_scope"], "expected": True, "required": True},
    ]
    write(frozen, {"schema_version": 1, "task_id": "demo", "reference_status": "frozen_demo",
                   "replay_required": True, "checks": checks, "artifacts": ["rows.json"]})
    base = {"schema_version": 1, "task_id": "demo",
            "values": {"axis": [10, 20], "y": [1.505, 2.0], "supports_scope": True},
            "artifact_sha256": {"rows.json": sha256(data.read_bytes()).hexdigest()}}
    digest = write(submission, base)
    record = {"schema_version": 1, "task_id": "demo", "run_id": "unique", "interventions": [],
              "termination": "completed", "replay": "passed", "submission_sha256": digest}
    write(receipt, record)
    return frozen, submission, receipt


def grade(scenario):
    config, submission, receipt = scenario
    return score_submission(config, submission.parent, receipt)


def test_independent_gate_keeps_equivalent_numeric_tolerance(scenario):
    assert grade(scenario)["autonomous_science_success"] is True
    _, _, path = scenario
    receipt = json.loads(path.read_bytes())
    receipt.update(interventions=[{"kind": "manual_answer_hint"}])
    write(path, receipt)
    result = grade(scenario)
    assert result["science"] == "passed"
    assert result["autonomous_science_success"] is False
    assert result["failure_categories"] == ["human_intervention"]


def test_swapped_axes_are_scientific_failure_and_hash_bound(scenario):
    _, submission, path = scenario
    values = json.loads(submission.read_bytes())
    values["values"]["axis"].reverse()
    digest = write(submission, values)
    unbound = grade(scenario)
    assert unbound["receipt_binding"] == "mismatch" and unbound["evidence"] == "incomplete"
    receipt = json.loads(path.read_bytes())
    receipt["submission_sha256"] = digest
    write(path, receipt)
    result = grade(scenario)
    assert result["science"] == "failed"
    assert result["evidence"] == "complete"
    assert result["failure_categories"] == ["scientific_definition"]
    assert result["checks"][1]["status"] == "passed"


def test_missing_evidence_and_symlinks_never_get_autonomous_pass(scenario):
    _, submission, _ = scenario
    data = submission.parent / "rows.json"
    old = data.with_name("raw.json")
    data.rename(old)
    result = grade(scenario)
    assert result["science"] == "passed"
    assert result["artifacts"][0]["status"] == "missing"
    assert result["failure_categories"] == ["insufficient_evidence"]
    data.symlink_to(old)
    assert grade(scenario)["artifacts"][0]["status"] == "invalid"


def test_pending_reference_and_duplicate_json(scenario):
    config, submission, _ = scenario
    submission.write_text('{"values":{},"values":{}}')
    assert grade(scenario)["submission_envelope"] == "invalid"
    write(config, {"schema_version": 1, "task_id": "demo", "reference_status": "reference_pending"})
    result = grade(scenario)
    assert result["science"] == "not_scored"
    assert result["autonomous_science_success"] is None
