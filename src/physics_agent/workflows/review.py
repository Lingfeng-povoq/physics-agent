"""Portable handoff commands and local numerical executors."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

from physics_agent.workflows.handoff import (
    identifier,
    inspect_packet,
    inspect_run,
    issue,
    preflight,
    record,
    require,
)
from physics_agent.workflows.recovery import read_json


def register(commands):
    roles = commands.add_parser("roles", help="Inspect stable research responsibilities")
    roles.add_argument("role", nargs="?")
    review = commands.add_parser("review", help="Issue, execute or reconcile a research handoff")
    actions = review.add_subparsers(dest="action", required=True)
    prepare = actions.add_parser("prepare", help="Prepare a review from a verified study")
    prepare.add_argument("case", choices=["nn40-local50", "hera318-readback"])
    prepare.add_argument("--id", required=True)
    prepare.add_argument("--supplement", type=Path)
    for key in ("study", "archive"):
        prepare.add_argument("--" + key, type=Path, required=True)
    prepare.add_argument("--minimum", choices=["self", "technical", "scientific", "blind"], default="self")
    prepare.add_argument("--allow-general", action="store_true")
    generic = actions.add_parser("issue", help="Freeze an explicit task and input allowlist")
    generic.add_argument("task", type=Path)
    generic.add_argument("--study", type=Path, required=True)
    generic.add_argument("--input", type=Path, action="append", required=True)
    generic.add_argument("--reference", type=Path, help="Private numerical evidence tree")
    worker = actions.add_parser(
        "solve", help="Compute a numerical response from the packet only, on stdout"
    )
    worker.add_argument("packet", type=Path)
    worker.add_argument("--attempt", required=True)
    for action in ("probe", "record", "run", "decide"):
        sub = actions.add_parser(action)
        sub.add_argument("directory", type=Path)
        if action in ("probe", "record"):
            sub.add_argument("file", type=Path)
        elif action == "run":
            sub.add_argument("--mode", choices=["self", "process"], required=True)
            sub.add_argument("--attempt", required=True, help="Idempotency key for this launch")
        else:
            sub.add_argument("--by", required=True)
            sub.add_argument("--disposition", choices=["adopt", "hold", "revise"], required=True)
            sub.add_argument("--reason", required=True)


CAPABILITIES = {
    "statistics": ["audit_axes", "solve_covariance"],
    "evolution": ["audit_members", "check_readback"],
}


def _local_role(task):
    role = task["role"]
    require(
        role in CAPABILITIES and set(task["required"]) == set(CAPABILITIES[role]),
        "no local worker for the requested capabilities",
    )
    return role


def solve_packet(packet, attempt):
    spec = inspect_packet(packet)
    if _local_role(spec["task"]) == "statistics":
        from physics_agent.tools.covariance_review import solve
    else:
        from physics_agent.tools.readback_review import solve
    result = solve(Path(packet) / "inputs")
    return dict(result, request_sha256=spec["request_sha256"], attempt=identifier(attempt))


def run_local(directory, mode, attempt):
    """Keep local numerical execution distinct from external scientific delegation."""
    require(mode in ("self", "process"), "external delegation requires an actual host")
    packet = Path(directory) / "packet"
    spec = inspect_packet(packet)
    task = spec["task"]
    by = task["coordinator"]
    role = _local_role(task)
    host = {
        "roles": [role],
        "mode": mode,
        "capabilities": CAPABILITIES[role],
        "read_only": True,
        "visibility": "shared",
        "isolation_evidence": None,
    }
    require(
        read_json(Path(directory) / "reference.json") is not None,
        "local runner requires numerical reference",
    )

    def emit(action, **fields):
        key = attempt if action == "reserve" else uuid4().hex
        if action != "reserve":
            fields["attempt"] = attempt
        return record(
            directory, dict(event_id=key, request_sha256=spec["request_sha256"], action=action, **fields)
        )

    state, changed = emit("reserve", host=host)
    if not changed or state["status"] != "reserved":
        return state, changed
    start = time.monotonic()

    def costs():
        return {"seconds": time.monotonic() - start, "tokens": None}

    if mode == "self":
        emit("started", actor=by, run_ref=f"self:{os.getpid()}:{attempt}")
        try:
            response = solve_packet(packet, attempt)
        except Exception as exc:
            return emit("failed", reason=f"{type(exc).__name__}: {exc}", costs=costs())
    else:
        cmd = [
            sys.executable,
            "-m",
            "physics_agent.cli",
            "review",
            "solve",
            str(packet),
            "--attempt",
            attempt,
        ]
        try:
            child = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        except OSError as exc:
            return emit("unavailable", reason=str(exc))
        with child:
            emit("started", actor=f"solver-{child.pid}", run_ref=f"process:{child.pid}:{attempt}")
            stdout, stderr = child.communicate()
        if child.returncode:
            return emit("failed", reason=f"exit {child.returncode}: {stderr.strip()}", costs=costs())
        try:
            response = json.loads(stdout)
        except ValueError as exc:
            return emit("failed", reason=f"invalid response: {exc}", costs=costs())

    emit("submit", response=response, answer_access="unknown", costs=costs())
    return emit("check", by=by)


def _summary(root, state, changed):
    last = state["attempts"][-1] if state["attempts"] else {}
    return {
        "directory": str(root),
        "status": state["status"],
        "changed": changed,
        "request_sha256": state["request_sha256"],
        "attempt": last.get("id"),
        "match": last.get("match"),
        "assurance": last.get("assurance"),
        "checks": last.get("checks"),
        "review_satisfied": state["review_satisfied"],
        "decision": state["decision"],
    }


def command(args):
    if args.command == "roles":
        from physics_agent.roles import ROLES, describe

        return describe(args.role) if args.role else [describe(k) for k in ROLES], 0
    if args.action == "solve":
        return solve_packet(args.packet, args.attempt), 0
    if args.action in ("prepare", "issue"):
        if args.action == "prepare":
            opts = {"minimum": args.minimum, "allow_general": args.allow_general}
            if args.case == "nn40-local50":
                from physics_agent.workflows.review_nn40 import prepare

                require(args.supplement, "nn40-local50 requires --supplement")
                root = prepare(args.study, args.id, args.archive, args.supplement, **opts)
            else:
                from physics_agent.workflows.review_hera import prepare

                require(args.supplement is None, "hera318-readback has no supplement")
                root = prepare(args.study, args.id, args.archive, **opts)
        else:
            reference = read_json(args.reference) if args.reference else None
            root = issue(args.study, read_json(args.task), args.input, reference=reference)
        state = inspect_run(root)
        return {
            "directory": str(root),
            "request_sha256": state["request_sha256"],
            "status": state["status"],
        }, 0
    root = args.directory
    if args.action == "probe":
        result = preflight(inspect_packet(root / "packet")["task"], read_json(args.file))
        return result, 0 if result["eligible"] else 1
    if args.action == "record":
        state, changed = record(root, read_json(args.file))
    elif args.action == "run":
        state, changed = run_local(root, args.mode, args.attempt)
    else:
        state = inspect_run(root)
        require(state["attempts"], "no review attempt")
        event = dict(
            action="decide",
            by=args.by,
            attempt=state["attempts"][-1]["id"],
            disposition=args.disposition,
            reason=args.reason,
            event_id=uuid4().hex,
            request_sha256=state["request_sha256"],
        )
        state, changed = record(root, event)
    result = _summary(root, state, changed)
    failed = state["status"] in ("unavailable", "failed") or (
        state["status"] == "checked" and not state["review_satisfied"]
    )
    return result, int(failed)
