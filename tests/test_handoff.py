"""Host simulations exercise the protocol. No external reviewer is launched here."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from physics_agent import cli
from physics_agent.roles import ROLES, describe
from physics_agent.workflows.handoff import (
    inspect_packet,
    inspect_run,
    issue,
    preflight,
    record,
)
from physics_agent.workflows.recovery import read_json

TASK = dict(
    id="correlations",
    parent_id="study",
    coordinator="lead",
    role="statistics",
    required=["audit_axes", "solve_covariance"],
    question="Does grouping preserve q?",
    deliverable="signed shift",
    stop="after one calculation",
    minimum="scientific",
    max_attempts=2,
    allow_general=False,
)
HOST = dict(
    mode="delegate",
    roles=["statistics"],
    capabilities=TASK["required"],
    read_only=True,
    visibility="shared",
    isolation_evidence=None,
)
COSTS = dict(tokens=None, seconds=2.0)


def freeze(tmp, **changes):
    data = tmp / "measurements"
    data.write_text("frozen")
    return issue(tmp, dict(TASK, **changes), [data], reference={"q": 1.5, "n": 4})


def send(root, action, event_id=None, attempt="first", **kw):
    sha = read_json(root / "packet/request.json")["request_sha256"]
    if action != "reserve":
        kw["attempt"] = attempt
    return record(
        root,
        dict(
            action=action,
            request_sha256=sha,
            event_id=event_id or (attempt if action == "reserve" else action + "-" + attempt),
            **kw,
        ),
    )


def response(root, **changes):
    reply = dict(
        request_sha256=inspect_run(root)["request_sha256"],
        attempt="first",
        tools={"code": "v1"},
        evidence={"q": 1.5, "n": 4},
        method="direct",
        finding="difference measured",
        limitations="conditional",
    )
    return dict(reply, **changes)


def start(root, host=HOST, actor="reviewer"):
    send(root, "reserve", host=host)
    send(root, "started", actor=actor, run_ref="test-run")


def submit(root, access="unknown", **changes):
    return send(root, "submit", response=response(root, **changes), answer_access=access, costs=COSTS)


def decide(root, disposition="adopt", by="lead"):
    return send(root, "decide", by=by, disposition=disposition, reason="checked against the specified axes")


def test_roles_and_skill_paths(capsys):
    assert cli.main(["roles"]) == 0
    cards = json.loads(capsys.readouterr().out)
    assert len(cards) == len(ROLES) == 7
    for card in cards:
        assert describe(card["id"]) == card
        for skill in card["skills"]:
            assert (Path(__file__).parents[1] / ".agents/skills" / skill / "SKILL.md").is_file()
    assert cli.main(["roles", "fake"]) == 2


def test_idempotency_conflicts_and_input_tampering(tmp_path):
    root = freeze(tmp_path)
    assert freeze(tmp_path) == root
    with pytest.raises(ValueError, match="ID conflict"):
        freeze(tmp_path, minimum="self")
    with pytest.raises(ValueError, match="ID conflict"):
        issue(tmp_path, TASK, [tmp_path / "measurements"], reference={"q": 0})
    with pytest.raises(ValueError):
        freeze(tmp_path, id="../escape")
    (root / "packet/inputs/measurements").write_text("edited")
    with pytest.raises(ValueError, match="input evidence"):
        inspect_run(root)
    assert cli.main(["status", str(root)]) == 2


def test_duplicate_reservations_are_not_launch_instructions(tmp_path):
    root = freeze(tmp_path)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: send(root, "reserve", host=HOST)[1], range(2)))
    assert sorted(results) == [False, True]
    with pytest.raises(ValueError, match="event ID conflict"):
        send(root, "reserve", host=dict(HOST, roles=[]))
    with pytest.raises(ValueError, match="already reserved"):
        send(root, "reserve", attempt="dup", host=HOST)
    with pytest.raises(ValueError, match="revision"):
        record(root, {"request_sha256": "stale"})


def test_failed_launch_fallback_and_limits(tmp_path):
    root = freeze(tmp_path, allow_general=True)
    general = dict(HOST, roles=["general"])
    assert not preflight(TASK, general)["eligible"]
    assert not preflight(TASK, dict(HOST, read_only=False))["eligible"]
    assert preflight(TASK, dict(HOST, capabilities=[]))["missing"] == TASK["required"]
    state, _ = send(root, "reserve", host=dict(HOST, roles=[]))
    assert state["status"] == "unavailable" and "actor" not in state["attempts"][0]
    with pytest.raises(ValueError, match="pending reservation"):
        send(root, "started", actor="unregistered", run_ref="none")
    state, _ = send(root, "reserve", attempt="second", host=general)
    assert state["attempts"][1]["match"]["selected_role"] == "general"
    state, _ = send(root, "unavailable", attempt="second", reason="launch rejected")
    assert all("started" not in a for a in state["attempts"])
    with pytest.raises(ValueError, match="budget"):
        send(root, "reserve", attempt="third", host=HOST)


def test_stop_before_retry_and_no_recycled_opinion(tmp_path):
    root = freeze(tmp_path)
    start(root)
    send(root, "cancel", reason="unresponsive")
    with pytest.raises(ValueError, match="already reserved"):
        send(root, "reserve", attempt="again", host=HOST)
    send(root, "stopped", reason="host confirmed", costs=COSTS)
    send(root, "reserve", attempt="again", host=HOST)
    with pytest.raises(ValueError, match="duplicate run"):
        send(root, "started", attempt="again", actor="r", run_ref="test-run")
    send(root, "started", attempt="again", actor="r", run_ref="run2")
    with pytest.raises(ValueError, match="stale response"):
        send(root, "submit", attempt="again", response=response(root), answer_access="visible", costs=COSTS)
    state, _ = send(root, "failed", attempt="again", reason="solver unavailable", costs=COSTS)
    assert state["status"] == "failed" and not state["review_satisfied"]


@pytest.mark.parametrize(
    "actor,visibility,proof,access,grade",
    [
        ("lead", "isolated", "attestation", "excluded", "self"),
        ("r", "shared", "attestation", "excluded", "scientific"),
        ("r", "unknown", None, "unknown", "scientific"),
        ("r", "isolated", "attestation", "visible", "scientific"),
        ("r", "isolated", None, "excluded", "scientific"),
        ("r", "isolated", "attestation", "excluded", "blind"),
    ],
)
def test_blind_requires_host_and_review_evidence(tmp_path, actor, visibility, proof, access, grade):
    root = freeze(tmp_path, minimum="blind")
    start(root, dict(HOST, visibility=visibility, isolation_evidence=proof), actor)
    with pytest.raises(ValueError, match="seal"):
        send(root, "check", by="lead")
    submit(root, access)
    with pytest.raises(ValueError, match="first"):
        decide(root)
    state, _ = send(root, "check", by="lead")
    assert state["attempts"][0]["assurance"] == grade
    assert state["review_satisfied"] == (grade == "blind")
    with pytest.raises(ValueError, match="coordinator"):
        decide(root, by="reviewer")
    if grade == "blind":
        assert decide(root)[0]["status"] == "adopted"
    else:
        with pytest.raises(ValueError, match="insufficient"):
            decide(root)
        assert decide(root, "hold")[0]["status"] == "held"


@pytest.mark.parametrize(
    "wrong",
    [
        {"q": 1.5002, "n": 4},
        {"q": 1.5, "n": 4.0},
        {"q": 1.5},
        {"q": 1.5, "n": 4, "extra": 0},
        {"q": True, "n": 4},
    ],
)
def test_disagreements_survive_a_positive_opinion(tmp_path, wrong):
    root = freeze(tmp_path)
    start(root)
    submit(root, evidence=wrong, finding="Everything passed")
    state, _ = send(root, "check", by="lead")
    assert state["attempts"][0]["checks"]["differences"]
    with pytest.raises(ValueError, match="insufficient"):
        decide(root)
    assert decide(root, "revise")[0]["status"] == "revision_requested"


def test_sealed_artifacts(tmp_path):
    root = freeze(tmp_path)
    start(root)
    submit(root)
    with pytest.raises(ValueError, match="event ID conflict"):
        submit(root, finding="edited")
    state = inspect_run(root)
    state["review_satisfied"] = True
    (root / "workflow.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="ledger changed"):
        inspect_run(root)
    (root / "packet/answer").touch()
    with pytest.raises(ValueError, match="unexpected packet"):
        inspect_packet(root / "packet")


def test_qualitative_handoff_needs_separate_coordinator_assessment(tmp_path):
    source = tmp_path / "excerpt.txt"
    source.write_text("Section A")
    task = tmp_path / "task.json"
    task.write_text(json.dumps(dict(TASK, role="literature", required=["read_sources"])))
    assert cli.main(["review", "issue", str(task), "--input", str(source), "--study", str(tmp_path)]) == 0
    root = tmp_path / TASK["id"]
    host = dict(HOST, roles=["literature"], capabilities=["read_sources"])
    start(root, host)
    submit(root, evidence={"section": "A"})
    with pytest.raises(ValueError, match="assessment"):
        send(root, "check", by="lead")
    state, _ = send(
        root,
        "check",
        by="lead",
        assessment={
            "outcome": "supported",
            "source": "excerpt.txt",
            "verification": "checked section heading",
        },
    )
    assert state["attempts"][0]["checks"]["method"] == "coordinator_assessment"
    assert decide(root)[0]["status"] == "adopted"
