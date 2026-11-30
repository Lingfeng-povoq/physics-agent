"""Score a sealed, data-only submission against an administrator contract."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path, PurePosixPath

from physics_agent.state.records import write_json


_EXECUTION = {
    "completed": None,
    "asset_error": "asset_environment",
    "execution_failed": "execution",
    "time_limit": "budget",
    "resource_limit": "budget",
    "not_started": "execution",
}
_REPLAY = ("passed", "failed", "not_run")
_REFERENCE = ("reference_pending", "frozen_demo", "frozen")
_MAX_JSON = 4 * 1024**2
_MISSING = object()


def _object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def _nonfinite(value):
    raise ValueError(f"nonfinite JSON number {value}")


def _float(value):
    number = float(value)
    return number if math.isfinite(number) else _nonfinite(value)


def _json(path):
    with path.open("rb") as stream:
        raw = stream.read(_MAX_JSON + 1)
    if len(raw) > _MAX_JSON:
        raise ValueError("JSON exceeds the small scoring format limit")
    obj = json.loads(raw, object_pairs_hook=_object, parse_float=_float, parse_constant=_nonfinite)
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object")
    return obj, sha256(raw).hexdigest()


def _file(root, relative):
    route = PurePosixPath(relative)
    if (not route.parts or route.is_absolute() or ".." in route.parts
            or route.as_posix() != relative):
        raise ValueError("noncanonical artifact path")
    item = root
    for part in route.parts:
        item = item / part
        if item.is_symlink():
            raise ValueError("symlink in submission")
    if not item.is_file():
        raise FileNotFoundError(relative)
    return item


def _value(values, path):
    for key in path:
        if not isinstance(values, dict) or key not in values:
            return _MISSING
        values = values[key]
    return values


def _numbers(value, prefix=()):
    if isinstance(value, list):
        if not value:
            raise ValueError("numeric arrays cannot be empty")
        for i, child in enumerate(value):
            yield from _numbers(child, (*prefix, i))
    elif type(value) in (int, float) and math.isfinite(float(value)):
        yield prefix, float(value)
    else:
        raise ValueError("numeric checks expect finite real scalars or arrays")


def _check(contract_item, observed):
    expected = contract_item["expected"]
    if observed is _MISSING:
        return {"status": "missing"}
    result = {"observed": observed}
    if contract_item["kind"] == "equals":
        # JSON booleans and numbers have different meanings.
        equal = json.dumps(observed, sort_keys=True) == json.dumps(expected, sort_keys=True)
        return {**result, "status": "passed" if equal else "failed"}
    try:
        actual = dict(_numbers(observed))
    except (ValueError, OverflowError):
        return {**result, "status": "failed", "detail": "nonfinite or nonnumeric data"}
    target = dict(_numbers(expected))
    if actual.keys() != target.keys():
        return {**result, "status": "failed", "detail": "numeric shape differs"}
    atol, rtol = contract_item["atol"], contract_item["rtol"]
    errors = {index: abs(actual[index] - value) for index, value in target.items()}
    failures = [list(index) for index, value in target.items()
                if errors[index] > atol + rtol * abs(value)]
    maximum = max(errors.values())
    return {
        **result, "status": "failed" if failures else "passed",
        "max_abs_error": maximum if math.isfinite(maximum) else None,
        "failed_index_count": len(failures), "failed_indices": failures[:20],
        "atol": atol, "rtol": rtol,
    }


def _digest(path):
    from hashlib import file_digest

    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _artifact(root, declarations, name):
    try:
        item = _file(root, name)
    except FileNotFoundError:
        return {"path": name, "status": "missing"}
    except ValueError as error:
        return {"path": name, "status": "invalid", "detail": str(error)}
    digest = _digest(item)
    declared = declarations.get(name)
    return {"path": name, "status": "passed" if digest == declared and item.stat().st_size else "invalid",
            "sha256": digest, "declared_sha256": declared, "bytes": item.stat().st_size}


def _contract(contract):
    if (contract.get("schema_version") != 1 or contract.get("reference_status") not in _REFERENCE
            or not isinstance(contract.get("task_id"), str) or not contract["task_id"]):
        raise ValueError("invalid administrator contract envelope")
    if contract["reference_status"] == "reference_pending":
        return
    if type(contract["replay_required"]) is not bool:
        raise ValueError("declare the replay requirement explicitly")
    checks, artifacts = contract["checks"], contract["artifacts"]
    if (not checks or not artifacts or len({item["id"] for item in checks}) != len(checks)
            or len(set(artifacts)) != len(artifacts)):
        raise ValueError("frozen contracts need unique checks and artifacts")
    for item in checks:
        if (type(item["required"]) is not bool or not item["path"]
                or not all(isinstance(part, str) and part for part in item["path"])
                or item["category"] not in ("scientific_definition", "numeric_statistics", "claim_consistency")
                or item["kind"] not in ("equals", "numeric")):
            raise ValueError("invalid frozen scientific check")
        if item["kind"] == "numeric":
            if any(type(item[k]) not in (int, float) or not math.isfinite(item[k]) or item[k] < 0
                   for k in ("atol", "rtol")):
                raise ValueError("invalid numeric tolerance")
            tuple(_numbers(item["expected"]))
    if not any(i["required"] and i["kind"] == "numeric" for i in checks):
        raise ValueError("the prototype requires a mandatory quantitative check")


def score_submission(contract_path, snapshot, receipt_path):
    """Use a read-only snapshot and evaluator-owned receipt. Never run submission code."""
    contract, contract_sha = _json(Path(contract_path))
    _contract(contract)
    receipt, receipt_sha = _json(Path(receipt_path))
    execution = receipt["termination"]
    replay = receipt["replay"]
    bound_digest = receipt["submission_sha256"]
    if (receipt.get("schema_version") != 1 or execution not in _EXECUTION or replay not in _REPLAY
            or (bound_digest is not None and (not isinstance(bound_digest, str)
                                             or len(bound_digest) != 64
                                             or any(c not in "0123456789abcdef" for c in bound_digest)))
            or not isinstance(receipt["interventions"], list)
            or receipt["task_id"] != contract["task_id"]
            or not isinstance(receipt.get("run_id"), str) or not receipt["run_id"]):
        raise ValueError("invalid evaluator receipt")
    reference = contract["reference_status"]
    causes = {_EXECUTION[execution]} - {None}
    if receipt["interventions"]:
        causes.add("human_intervention")
    if replay == "failed":
        causes.add("reproduction")
    report = {
        "schema_version": 1, "task_id": contract["task_id"], "run_id": receipt["run_id"],
        "reference_status": reference, "contract_sha256": contract_sha, "receipt_sha256": receipt_sha,
        "execution": execution, "reproduction": replay, "interventions": receipt["interventions"],
    }
    if reference == "reference_pending":
        return {**report, "submission_sha256": None, "science": "not_scored",
                "evidence": "not_scored", "autonomous_science_success": None,
                "checks": [], "artifacts": [], "failure_categories": sorted(causes)}

    root = Path(snapshot).resolve(strict=True)
    try:
        submission, submission_sha = _json(_file(root, "submission.json"))
        declarations = submission["artifact_sha256"]
        metrics = submission["values"]
        if (submission.get("task_id") != contract["task_id"] or submission.get("schema_version") != 1
                or not isinstance(declarations, dict) or not isinstance(metrics, dict)):
            raise ValueError("submission envelope differs from the contract")
        envelope = "passed"
    except FileNotFoundError:
        envelope, metrics, declarations, submission_sha = "missing", {}, {}, None
    except (ValueError, KeyError, RecursionError, OverflowError):
        envelope, metrics, declarations, submission_sha = "invalid", {}, {}, None
    checks = [
        {**{key: item[key] for key in ("id", "category", "required")},
         **_check(item, _value(metrics, item["path"]))}
        for item in contract["checks"]
    ]
    artifacts = [_artifact(root, declarations, name) for name in contract["artifacts"]]
    receipt_binding = submission_sha == bound_digest
    core = [item for item in checks if item["required"]]
    complete = (envelope == "passed" and receipt_binding
                and all(item["status"] == "passed" for item in artifacts)
                and all(item["status"] != "missing" for item in core))
    evidence = "complete" if complete else "incomplete"
    if evidence != "complete":
        causes.add("insufficient_evidence")
    causes.update(item["category"] for item in core if item["status"] == "failed")
    science = ("failed" if any(item["status"] == "failed" for item in core) else
               "incomplete" if any(item["status"] == "missing" for item in core) else "passed")
    if contract["replay_required"] and replay != "passed":
        causes.add("reproduction")
    autonomous = (execution == "completed" and science == "passed" and evidence == "complete"
                  and not receipt["interventions"] and "reproduction" not in causes)
    return {**report, "submission_sha256": submission_sha, "submission_envelope": envelope,
            "receipt_binding": "matched" if receipt_binding else "mismatch",
            "science": science, "evidence": evidence, "autonomous_science_success": autonomous,
            "checks": checks, "artifacts": artifacts, "failure_categories": sorted(causes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report = score_submission(args.contract, args.snapshot, args.receipt)
    if args.report.exists():
        parser.error("choose a new score-report path")
    write_json(args.report, report)
    return 0 if report["autonomous_science_success"] is True else (
        3 if report["autonomous_science_success"] is None else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
