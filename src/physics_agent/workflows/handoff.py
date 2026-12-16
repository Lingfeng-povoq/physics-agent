"""Local, single-writer research handoffs. Only the host can attest an actual launch.

The packet is the only material intended for the executor. A host must provide
access controls and actual identity evidence. The ledger is not a sandbox.
"""

import math
import re
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from physics_agent.roles import describe
from physics_agent.state.records import files_record, now, write_json
from physics_agent.validation.review import compare, validate_reference
from physics_agent.workflows.recovery import canonical_hash, read_json


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fields(value, names):
    require(isinstance(value, dict) and set(value) == set(names.split()), f"expected fields: {names}")


def label(value):
    require(isinstance(value, str) and value.strip(), "missing text")
    return value


def identifier(value):
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}", label(value)), "invalid identifier")
    return value


def names(items):
    require(isinstance(items, list), "expected a list of capabilities")
    unique = {identifier(item) for item in items}
    require(len(unique) == len(items), "duplicate capability")
    return unique


def _validate(task):
    fields(
        task,
        "id parent_id coordinator role question deliverable stop required minimum allow_general max_attempts",
    )
    for k in ("id", "parent_id", "coordinator"):
        identifier(task[k])
    require(task["id"] != task["parent_id"], "task cannot be its own parent")
    for k in ("question", "deliverable", "stop"):
        label(task[k])
    role = describe(task["role"])
    require(
        task["required"] and names(task["required"]) <= set(role["capabilities"]), "unsupported capability"
    )
    require(task["minimum"] in ("self", "technical", "scientific", "blind"), "invalid review requirement")
    require(type(task["allow_general"]) is bool, "explicit fallback policy required")
    require(type(task["max_attempts"]) is int and task["max_attempts"] >= 1, "invalid dispatch budget")
    return role


def _files(folder):
    paths = list(folder.iterdir())
    require(
        not folder.is_symlink() and all(p.is_file() and not p.is_symlink() for p in paths),
        "only regular files are allowed in the handoff",
    )
    return files_record(paths, folder)


@contextmanager
def _lock(folder):
    import fcntl

    with (folder / ".handoff.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def _save(root, state):
    # Detect accidental ledger edits. Host authorization lives outside this directory.
    state.pop("snapshot_sha256", None)
    state["snapshot_sha256"] = canonical_hash(state)
    write_json(root / "workflow.json", state)


def issue(study, task, inputs, *, reference=None):
    """Freeze an explicit flat input allowlist and reserve one ID per parent study."""
    role = _validate(task)
    if reference is not None:
        validate_reference(reference)
    study = Path(study)
    study.mkdir(parents=True, exist_ok=True)
    dest = study / task["id"]
    inputs = list(inputs)
    require(inputs and not dest.is_symlink(), "empty handoff or invalid destination")
    with _lock(study), TemporaryDirectory(dir=study) as tmp:
        root = Path(tmp) / "new"
        packet = root / "packet"
        data = packet / "inputs"
        data.mkdir(parents=True)
        for file in map(Path, inputs):
            identifier(file.name)
            require(
                file.is_file() and not file.is_symlink() and not (data / file.name).exists(),
                f"invalid or duplicate input: {file.name}",
            )
            shutil.copyfile(file, data / file.name)
        spec = {
            "schema": "research-task/v1",
            "role": role,
            "task": task,
            "access": "read packet only; return a separate response; no production or nested dispatch",
            "inputs": _files(data),
        }
        digest = canonical_hash(spec)
        write_json(packet / "request.json", dict(spec, request_sha256=digest))
        revision = canonical_hash(reference)
        if dest.exists():
            state = inspect_run(dest)
            require(
                (state["request_sha256"], state["reference_sha256"]) == (digest, revision),
                "task ID conflict; use a new revision",
            )
            return dest
        write_json(root / "reference.json", reference)
        state = {
            "schema": "research-handoff/v1",
            "request_sha256": digest,
            "reference_sha256": revision,
            "id": task["id"],
            "created": now(),
            "status": "requested",
            "attempts": [],
            "events": [],
            "review_satisfied": False,
            "decision": None,
        }
        _save(root, state)
        root.rename(dest)
    return dest


def inspect_packet(packet):
    packet = Path(packet)
    require(
        not packet.is_symlink()
        and {p.name for p in packet.iterdir()} == {"request.json", "inputs"}
        and not (packet / "request.json").is_symlink(),
        "unexpected packet contents",
    )
    spec = read_json(packet / "request.json")
    digest = spec.pop("request_sha256")
    require(spec["schema"] == "research-task/v1" and canonical_hash(spec) == digest, "request changed")
    require(_files(packet / "inputs") == spec["inputs"], "input evidence changed")
    return dict(spec, request_sha256=digest)


def inspect_run(root):
    root = Path(root)
    state = read_json(root / "workflow.json")
    digest = state.pop("snapshot_sha256", None)
    require(digest == canonical_hash(state), "handoff ledger changed")
    state["snapshot_sha256"] = digest
    spec = inspect_packet(root / "packet")
    require(
        state["schema"] == "research-handoff/v1"
        and state["id"] == spec["task"]["id"]
        and state["request_sha256"] == spec["request_sha256"],
        "wrong request revision",
    )
    require(
        canonical_hash(read_json(root / "reference.json")) == state["reference_sha256"],
        "primary result changed",
    )
    for attempt in state["attempts"]:
        require(attempt["match"] == preflight(spec["task"], attempt["host"]), "capability record changed")
        if "response_sha256" in attempt:
            require(canonical_hash(attempt["response"]) == attempt["response_sha256"], "opinion changed")
            require(attempt["assurance"] == _assurance(spec["task"], attempt), "review level changed")
    return state


def preflight(task, host):
    """Match capabilities claimed by a host. This does not create a worker."""
    fields(host, "mode roles capabilities read_only visibility isolation_evidence")
    require(type(host["read_only"]) is bool, "expected read_only boolean")
    require(
        host["isolation_evidence"] is None or isinstance(host["isolation_evidence"], str),
        "invalid isolation evidence",
    )
    require(host["mode"] in ("self", "process", "delegate"), "invalid execution mode")
    require(host["visibility"] in ("shared", "unknown", "isolated"), "invalid visibility")
    roles = names(host["roles"])
    missing = names(task["required"]) - names(host["capabilities"])
    selected = task["role"]
    if selected not in roles and task["allow_general"] and "general" in roles:
        selected = "general"
    reasons = []
    if selected not in roles:
        reasons.append("role_unavailable")
    if missing:
        reasons.append("missing_capabilities")
    if host["read_only"] is not True:
        reasons.append("read_only_unavailable")
    verified = (
        host["visibility"] == "isolated"
        and isinstance(host["isolation_evidence"], str)
        and bool(host["isolation_evidence"].strip())
    )
    return {
        "eligible": not reasons,
        "reasons": reasons,
        "missing": sorted(missing),
        "selected_role": selected if not reasons else None,
        "host_attests_isolation": verified,
    }


def _assurance(task, attempt):
    host = attempt["host"]
    if host["mode"] == "self" or attempt["actor"] == task["coordinator"]:
        return "self"
    if host["mode"] == "process":
        return "technical"
    if attempt["match"]["host_attests_isolation"] and attempt["answer_access"] == "excluded":
        return "blind"
    return "scientific"


def _submit(task, attempt, event):
    response = event["response"]
    fields(response, "request_sha256 attempt finding method limitations evidence tools")
    require(
        response["request_sha256"] == event["request_sha256"] and response["attempt"] == attempt["id"],
        "stale response",
    )
    for k in ("finding", "method", "limitations"):
        label(response[k])
    for k in ("tools", "evidence"):
        require(isinstance(response[k], dict) and response[k], f"missing {k}")
    for tool, version in response["tools"].items():
        label(tool)
        label(version)
    require(event["answer_access"] in ("visible", "unknown", "excluded"), "missing visibility record")
    attempt.update(
        response=response, response_sha256=canonical_hash(response), answer_access=event["answer_access"]
    )
    grade = _assurance(task, attempt)
    attempt.update(assurance=grade, blind=grade == "blind")


def _transition(state, task, event, reference):
    action = event["action"]
    event_fields = {
        "reserve": "host",
        "started": "attempt actor run_ref",
        "unavailable": "attempt reason",
        "cancel": "attempt reason",
        "stopped": "attempt reason costs",
        "failed": "attempt reason costs",
        "submit": "attempt response answer_access costs",
        "check": "attempt by",
        "decide": "attempt by disposition reason",
    }
    require(action in event_fields, "unknown handoff action")
    if action == "check" and reference is None:
        event_fields[action] += " assessment"
    fields(event, "event_id request_sha256 action " + event_fields[action])
    status = state["status"]
    if action == "reserve":
        require(status in ("requested", "unavailable", "failed", "stopped"), "already reserved or closed")
        require(len(state["attempts"]) < task["max_attempts"], "dispatch budget exhausted")
        match = preflight(task, event["host"])
        attempt = {"id": event["event_id"], "host": event["host"], "match": match, "requested": now()}
        state["attempts"].append(attempt)
        return "reserved" if match["eligible"] else "unavailable"
    require(state["attempts"] and event["attempt"] == state["attempts"][-1]["id"], "wrong attempt")
    attempt = state["attempts"][-1]
    if "reason" in event:
        label(event["reason"])
    if "costs" in event:
        costs = event["costs"]
        fields(costs, "seconds tokens")
        for value in costs.values():
            require(
                value is None or (type(value) in (float, int) and math.isfinite(value) and value >= 0),
                "invalid measured costs",
            )
        attempt.update(costs=costs, ended=now())
    if action == "started":
        require(status == "reserved", "no pending reservation")
        actor = identifier(event["actor"])
        if attempt["host"]["mode"] == "self":
            require(actor == task["coordinator"], "self check has wrong actor")
        run_ref = label(event["run_ref"])
        require(all(a.get("run_ref") != run_ref for a in state["attempts"]), "duplicate run reference")
        attempt.update(actor=actor, run_ref=run_ref, started=now())
        return "running"
    if action in ("unavailable", "failed", "cancel", "stopped"):
        expected = {
            "unavailable": "reserved",
            "failed": "running",
            "cancel": "running",
            "stopped": "cancel_pending",
        }
        require(status == expected[action], "confirm the actual launch/stop state before retrying")
        attempt[action + "_reason"] = event["reason"]
        return "cancel_pending" if action == "cancel" else action
    if action == "submit":
        require(status == "running", "result without a running executor")
        _submit(task, attempt, event)
        return "submitted"
    require(event["by"] == task["coordinator"], "only the coordinator can check or decide")
    if action == "check":
        require(status == "submitted", "seal the response before comparison")
        if reference is None:
            assessment = event["assessment"]
            fields(assessment, "outcome source verification")
            require(assessment["outcome"] in ("supported", "disputed", "unassessed"), "invalid assessment")
            label(assessment["source"])
            label(assessment["verification"])
            checks = {
                "status": assessment["outcome"],
                "method": "coordinator_assessment",
                "source": assessment["source"],
                "verification": assessment["verification"],
            }
        else:
            checks = compare(reference, attempt["response"]["evidence"])
        attempt["checks"] = checks
        grades = ("self", "technical", "scientific", "blind")
        state["review_satisfied"] = checks["status"] in ("matched", "supported") and grades.index(
            attempt["assurance"]
        ) >= grades.index(task["minimum"])
        return "checked"
    require(status == "checked", "check the returned evidence first")
    disposition = event["disposition"]
    require(disposition in ("adopt", "revise", "hold"), "invalid disposition")
    if disposition == "adopt":
        require(state["review_satisfied"], "insufficient evidence or review independence")
    state["decision"] = {
        "by": event["by"],
        "disposition": disposition,
        "reason": event["reason"],
        "response_sha256": attempt["response_sha256"],
    }
    return {"adopt": "adopted", "revise": "revision_requested", "hold": "held"}[disposition]


def record(root, event):
    """Host-only entry point. Duplicate events are idempotent, never an instruction to relaunch."""
    root = Path(root)
    with _lock(root):
        state = inspect_run(root)
        task = read_json(root / "packet/request.json")["task"]
        require(event["request_sha256"] == state["request_sha256"], "wrong task revision")
        key = identifier(event["event_id"])
        digest = canonical_hash(event)
        for row in state["events"]:
            if row["id"] == key:
                require(row["sha256"] == digest, "event ID conflict")
                return state, False
        status = _transition(state, task, event, read_json(root / "reference.json"))
        state["status"] = status
        state["attempts"][-1]["status"] = status
        state["events"].append(
            {
                "id": key,
                "action": event["action"],
                "at": now(),
                "sha256": digest,
                "status": status,
                "reason": event.get("reason"),
            }
        )
        _save(root, state)
        return state, True
