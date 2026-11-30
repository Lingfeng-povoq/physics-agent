"""Bind pilot scoring to an external run record, actual replay and open review."""

import argparse
import json
from pathlib import Path

from physics_agent.state.records import write_json
from .submission_score import _MISSING, _check, _digest, _file, _json, _value, score_submission


def _replay_status(replay_dir, snapshot, digest, public_manifest_digest):
    if replay_dir is None:
        return "not_run", None
    evidence_path = replay_dir / "replay.json"
    evidence, evidence_digest = _json(evidence_path)
    if (evidence.get("submission_sha256") != digest
            or evidence.get("public_manifest_sha256") != public_manifest_digest
            or evidence.get("status") != "passed"):
        return "failed", evidence_digest
    worker = evidence["worker"]
    if (worker.get("exit_status") != 0 or worker.get("timed_out")
            or worker["log_sha256"] != _digest(replay_dir / "worker.log")):
        return "failed", evidence_digest
    for name in ("values.json", "trace.json"):
        output, output_digest = _json(_file(replay_dir / "output", name))
        original, _ = _json(_file(snapshot, name))
        if output != original or evidence["output_sha256"].get(name) != output_digest:
            return "failed", evidence_digest
    return "passed", evidence_digest


def _trace_check(rule, snapshot, values):
    try:
        trace, _ = _json(_file(snapshot, "trace.json"))
        observed = _value(trace, rule["path"])
    except (FileNotFoundError, ValueError):
        return {"status": "missing"}
    if rule["kind"] == "numeric":
        expected = _value(values, rule["values_path"])
        if expected is _MISSING:
            return {"status": "missing"}
        try:
            return _check({**rule, "expected": expected}, observed)
        except (ValueError, OverflowError):
            return {"status": "failed", "detail": "invalid submitted convergence baseline"}
    return _check(rule, observed)


def grade(contract_path, snapshot, execution_record, output, *, replay_dir=None, review_path=None):
    """Use only administrator-provided execution, replay and judgment records."""
    snapshot = Path(snapshot)
    contract_path = Path(contract_path)
    output = Path(output)
    output.mkdir()
    contract, _ = _json(contract_path)
    execution, execution_digest = _json(Path(execution_record))
    try:
        submission, submission_digest = _json(_file(snapshot, "submission.json"))
    except (FileNotFoundError, ValueError):
        submission, submission_digest = {}, None
    if execution["task_id"] != contract["task_id"]:
        raise ValueError("run and contract task differ")
    manifest = execution["public_manifest_sha256"]
    if manifest != contract["public_manifest_sha256"]:
        raise ValueError("run and frozen public input differ")
    try:
        replay, replay_digest = _replay_status(
            Path(replay_dir) if replay_dir else None, snapshot, submission_digest, manifest)
    except (FileNotFoundError, KeyError, ValueError):
        replay, replay_digest = "failed", None
    receipt = {
        **{k: execution[k] for k in ("schema_version", "task_id", "run_id", "termination",
                                    "submission_sha256", "interventions")},
        "execution_record_sha256": execution_digest,
        "replay": replay, "replay_evidence_sha256": replay_digest,
    }
    receipt_path = output / "receipt.json"
    write_json(receipt_path, receipt)
    report = score_submission(contract_path, snapshot, receipt_path)
    trace = _trace_check(contract["trace_check"], snapshot, submission.get("values", {}))
    trace.pop("observed", None)
    causes = set(report["failure_categories"])
    if trace["status"] != "passed":
        causes.add("insufficient_evidence" if trace["status"] == "missing" else "convergence_or_trace")
    review_status = "not_required"
    review_digest = None
    if contract.get("requires_open_review"):
        try:
            review, review_digest = _json(Path(review_path)) if review_path else ({}, None)
        except (FileNotFoundError, ValueError):
            review, review_digest = {}, None
        judgment = review.get("criteria", {})
        accepted = (review.get("submission_sha256") == submission_digest
                    and set(judgment) == set(contract["review_criteria"])
                    and all(v == "passed" for v in judgment.values())
                    and _value(submission, ["values", "decision"]) in contract["allowed_decisions"]
                    and bool(review.get("reviewer")))
        review_status = "passed" if accepted else "failed" if review else "pending"
        if review_status != "passed":
            causes.add("open_review")
    report.update(trace_check=trace, open_review=review_status, open_review_sha256=review_digest,
                  failure_categories=sorted(causes),
                  autonomous_science_success=(report["autonomous_science_success"]
                                               and trace["status"] == "passed"
                                               and review_status in ("passed", "not_required")))
    write_json(output / "grade.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("contract","snapshot","execution","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--replay",type=Path)
    parser.add_argument("--review",type=Path)
    args = parser.parse_args()
    report = grade(args.contract,args.snapshot,args.execution,args.output,
                   replay_dir=args.replay,review_path=args.review)
    return 0 if report["autonomous_science_success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
