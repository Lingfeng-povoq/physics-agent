"""End-to-end numerical review including a real subprocess and optional frozen archives."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from physics_agent import cli
from physics_agent.tools import covariance_review, readback_review
from physics_agent.workflows import review
from physics_agent.workflows.handoff import inspect_run, issue
from physics_agent.workflows.recovery import read_json


def block(path, *, names=("a", "b"), covariance=((1.0, 0.5), (0.5, 1.0))):
    np.savez(
        path,
        point_id=names,
        process=["NC", "jets"],
        D=[2.0, 2.0],
        T=[1.0, 1.0],
        C_exp=covariance,
        C_t0=np.identity(2),
    )


def synthetic(tmp_path, minimum="self"):
    source = tmp_path / "exp.npz"
    block(source)
    task = dict(
        id="a",
        parent_id="study",
        coordinator="lead",
        role="statistics",
        required=["audit_axes", "solve_covariance"],
        question="Does grouping preserve q?",
        deliverable="signed shift",
        stop="after one calculation",
        minimum=minimum,
        max_attempts=2,
        allow_general=False,
    )
    reference = {}
    for kind, q in (("exp", 4 / 3), ("t0", 2.0)):
        reference[kind] = {
            "blocks": {"exp": dict(n=2, chi2=q, delta_chi2=q - 2, zero_cross_process_chi2=2.0)},
            "groups": {k: dict(n=1, chi2=1.0) for k in ("NC", "jets")},
            "total": dict(
                n=2, per_point=q / 2, process_weighted=1.0, zero_cross_process=1.0, delta_chi2=q - 2
            ),
        }
    return issue(tmp_path, task, [source], reference=reference)


@pytest.mark.parametrize("mode", ["self", "process"])
def test_both_paths_idempotent_frozen_numerical_only(tmp_path, mode, capsys):
    root = synthetic(tmp_path)
    cmd = ["review", "run", str(root), "--mode", mode, "--attempt", "one"]
    assert cli.main(cmd) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["changed"] and result["checks"]["status"] == "matched" and not result["decision"]
    state = inspect_run(root)
    attempt = state["attempts"][0]
    assert attempt["assurance"] == ("self" if mode == "self" else "technical")
    assert attempt["response"]["evidence"]["exp"]["total"]["delta_chi2"] == pytest.approx(-2 / 3)
    assert not attempt["blind"]
    assert cli.main(cmd) == 0 and not json.loads(capsys.readouterr().out)["changed"]
    assert inspect_run(root) == state
    assert (
        cli.main(
            [
                "review",
                "decide",
                str(root),
                "--by",
                "lead",
                "--disposition",
                "adopt",
                "--reason",
                "Adopt the signed shift only",
            ]
        )
        == 0
    )
    assert cli.main(["status", str(root)]) == 0
    assert inspect_run(root)["status"] == "adopted"


def test_launch_failure_and_insufficient_review(tmp_path, monkeypatch):
    root = synthetic(tmp_path, minimum="scientific")

    def fail(*args, **kwargs):
        raise OSError("worker launch failed")

    with monkeypatch.context() as patch:
        patch.setattr(review.subprocess, "Popen", fail)
        state, _ = review.run_local(root, "process", "first")
        assert state["status"] == "unavailable" and "actor" not in state["attempts"][0]
    state, _ = review.run_local(root, "process", "second")
    assert state["attempts"][-1]["checks"]["status"] == "matched" and not state["review_satisfied"]
    assert (
        cli.main(
            [
                "review",
                "decide",
                str(root),
                "--by",
                "lead",
                "--disposition",
                "adopt",
                "--reason",
                "the numbers match",
            ]
        )
        == 2
    )


def test_external_host_cli(tmp_path):
    root = synthetic(tmp_path)
    host = dict(
        mode="process",
        capabilities=["audit_axes", "solve_covariance"],
        roles=["statistics"],
        visibility="shared",
        read_only=True,
        isolation_evidence=None,
    )
    path = tmp_path / "event.json"
    path.write_text(json.dumps(host))
    assert cli.main(["review", "probe", str(root), str(path)]) == 0 and not inspect_run(root)["attempts"]
    path.write_text(
        json.dumps(
            dict(
                event_id="r",
                action="reserve",
                host=host,
                request_sha256=inspect_run(root)["request_sha256"],
            )
        )
    )
    assert cli.main(["review", "record", str(root), str(path)]) == 0
    assert inspect_run(root)["status"] == "reserved"


def test_covariance_and_axis_controls(tmp_path):
    block(tmp_path / "a.npz", covariance=[[1, 2], [2, 1]])
    with pytest.raises(ValueError, match="positive definite"):
        covariance_review.solve(tmp_path)
    block(tmp_path / "a.npz", covariance=[[1, 0], [1, 1]])
    with pytest.raises(ValueError, match="asymmetric"):
        covariance_review.solve(tmp_path)
    block(tmp_path / "a.npz")
    block(tmp_path / "b.npz")
    with pytest.raises(ValueError, match="overlapping"):
        covariance_review.solve(tmp_path)


def test_readback_counts_and_signed_change(tmp_path):
    data = dict(
        dataset=np.array(["d", "d"]),
        point_id=np.array([0, 1]),
        planned_replicas=np.array([7, 9]),
        postfit_origins=np.array([9]),
        network=np.array([[1.0, 1.0], [1.0, 1.0]]),
        evolved=np.array([[1.0 + 4e-6, 1.0], [1.0, 0.5]]),
        real=np.zeros(2),
        cov_fit=np.eye(2),
    )
    np.savez(tmp_path / "case.npz", **data)
    rows = readback_review.solve(tmp_path)["evidence"]["case"]
    assert rows["7"]["published_error_member_or_zero"] == 0 and rows["7"]["failures"]["count"] == 0
    assert rows["9"]["published_error_member_or_zero"] == 1
    assert rows["9"]["failures"] == {"count": 1, "d/1": -0.5}
    assert rows["9"]["delta_chi2_per_point"] == pytest.approx(-0.375)
    with pytest.raises(ValueError, match="axis"):
        readback_review._round(dict(data, postfit_origins=np.array([7, 7])))


@pytest.mark.parametrize("case, count", [("nn40-local50", 138), ("hera318-readback", 84)])
def test_real_two_modes(tmp_path, case, count):
    if case == "nn40-local50":
        folder = os.environ.get("PDF_AGENT_NN40_ARCHIVES")
        if not folder:
            pytest.skip("set PDF_AGENT_NN40_ARCHIVES for the private case")
        args = [
            "--archive",
            str(Path(folder) / "pdf-agent-phase2-global-fit-v1.zip"),
            "--supplement",
            str(Path(folder) / "pdf-agent-phase2-supplement-v1.zip"),
        ]
    else:
        archive = os.environ.get("PDF_AGENT_HERA318_ARCHIVE")
        if not archive:
            pytest.skip("set PDF_AGENT_HERA318_ARCHIVE to the private M3 ZIP")
        args = ["--archive", archive]
    study = tmp_path / "self"
    assert cli.main(["review", "prepare", case, "--id", "same", "--study", str(study), *args]) == 0
    root = study / "same"
    packet = root / "packet"
    spec = read_json(packet / "request.json")
    assert not (packet / "reference.json").exists()
    other = issue(
        tmp_path / "process",
        spec["task"],
        (packet / "inputs").iterdir(),
        reference=read_json(root / "reference.json"),
    )
    assert inspect_run(root)["request_sha256"] == inspect_run(other)["request_sha256"]
    for directory, mode in ((root, "self"), (other, "process")):
        state, _ = review.run_local(directory, mode, "attempt1")
        last = state["attempts"][-1]
        assert state["review_satisfied"] and last["checks"]["compared"] == count
        assert not last["blind"] and state["decision"] is None
        rows = last["response"]["evidence"]
        if case == "nn40-local50":
            assert rows["exp"]["total"]["n"] == 4618
            assert rows["exp"]["total"]["per_point"] == pytest.approx(1.160139064)
            assert rows["exp"]["blocks"]["NUCLEAR"]["delta_chi2"] < 0
            assert rows["t0"]["total"]["per_point"] == pytest.approx(1.233039109)
        else:
            assert rows["round1"]["5"]["failures"]["count"] == 24
            assert rows["round1"]["5"]["published_error_member_or_zero"] == 4
            assert rows["round1"]["5"]["delta_chi2_per_point"] == pytest.approx(-2.014722e-5)
            assert not any(row["failures"]["count"] for row in rows["round2"].values())
