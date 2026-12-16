"""Offline failure controls, plus opt-in tests on private, read-only ZIPs."""

from hashlib import sha256
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest

from physics_agent import cli
from physics_agent.tools.pdf_derived import Ensemble
from physics_agent.validation import nn40_archive as a
from physics_agent.validation import nn40_release as release


def test_veto_is_relative_to_pool_order():
    pool = dict(order=[1, 10, 2], passing=[1, 2],
                veto={"ChiSquared": [True, False, True], "Total": [True, False, True]})
    assert release.passing_candidates(pool) == [1, 2]
    with pytest.raises(ValueError, match="selection"):
        release.passing_candidates(dict(pool, order=[1, 2, 10]))
    pool["veto"]["Total"][1] = True
    with pytest.raises(ValueError, match="candidate 10"):
        release.passing_candidates(pool)


def test_matrix_prescription_and_axis_swap():
    cov = np.array([[3., 1.], [1., 2.]])
    rec = {"Cexp_sha": sha256(cov.tobytes()).hexdigest()}
    assert a._checked_covariance("A", {"C_exp": cov}, rec, "exp") is cov
    for wrong in (cov[::-1, :], cov[::-1, ::-1], cov * 1.2):
        with pytest.raises(ValueError, match="A: C_exp fingerprint"):
            a._checked_covariance("A", {"C_exp": wrong}, rec, "exp")


def test_grid_identity_values_and_shape():
    raw = b"PdfType: replica\nFormat: lhagrid1\nFromMCReplica: 3\n---\n0.1 1\n2\n21\n4\n0\n---\n"
    assert release.parse_grid(raw, 3)[1].tolist() == [4, 0]
    with pytest.raises(ValueError, match="origin"):
        release.parse_grid(raw, 0)
    with pytest.raises(ValueError, match="origin"):
        release.parse_grid(raw, 2)
    with pytest.raises(ValueError, match="values"):
        release.parse_grid(raw.replace(b"\n4\n", b"\nNaN\n"), 3)
    with pytest.raises(ValueError, match="dimensions"):
        release.parse_grid(raw.replace(b"\n4\n", b"\n"), 3)


def test_repeated_cost_and_incomplete_training():
    item = {"source": "A", "phase": "pilot", "stage": "n3fit", "candidate": "1", "exit": "0",
            "attempt": "v6", "start_utc": "start", "end_utc": "end", "category": "completed",
            "cpu_s": "3600", "calendar_less_pause_s": "30"}
    c = {"1": dict(item, attempt="stage1-v6", pool_pass="False")}
    result = release.audit_costs([item], c)
    assert result["cpu_hours_lower_bound"] == result["vetoed_training_cpu_hours"] == 1
    with pytest.raises(ValueError, match="duplicate"):
        release.audit_costs([item, item], c)
    with pytest.raises(ValueError, match="duplicate attempt"):
        release.audit_costs([item, dict(item, source="B")], c)
    with pytest.raises(ValueError, match="unaccounted"):
        release.audit_costs([], c)


def test_invalid_archive_is_not_a_success_and_output_cannot_be_overwritten(tmp_path):
    source, out = tmp_path / "bad.zip", tmp_path / "audit"
    source.write_bytes(b"not a validated input")
    args = ["replay", a.CASE, "--archive", str(source), "--supplement", str(source), "--output", str(out)]
    assert cli.main(args) == 2
    original = (out / "manifest.json").read_bytes()
    manifest = json.loads(original)
    assert manifest["stage"] == "archive" and manifest["status"] == "failed"
    assert not (out / "report.md").exists()
    assert cli.main(args) == 2
    assert (out / "manifest.json").read_bytes() == original


@pytest.fixture(scope="module")
def archives():
    folder = os.environ.get("PDF_AGENT_NN40_ARCHIVES")
    if not folder:
        pytest.skip("Set PDF_AGENT_NN40_ARCHIVES to run the two-archive integration tests")
    return [Path(folder) / f"pdf-agent-phase2-{tag}-v1.zip" for tag in ("global-fit", "supplement")]


def test_v1_release_replay(archives, tmp_path):
    out = tmp_path / "out"
    args = ["replay", a.CASE, "--archive", str(archives[0]), "--supplement", str(archives[1]),
            "--output", str(out)]
    assert cli.main(args) == 0
    assert cli.main(["status", str(out)]) == 0
    result = json.loads((out / "manifest.json").read_text())
    assert result["status"] == "passed" and result["inputs"]["payloads"] == [2154, 116]
    for artifact in result["artifacts"]:
        assert sha256((out / artifact["path"]).read_bytes()).hexdigest() == artifact["sha256"]
    scores = json.loads((out / "statistics.json").read_text())
    assert scores["points"]["retained"] == 4618
    for kind, full, weighted in [("exp", 1.160139064, 1.140656661), ("t0", 1.233039109, 1.210874051)]:
        row = scores["totals"][kind]
        assert row["member0_per_point"] is None
        assert len(row["groups"]) == 12 and row["per_point"] == pytest.approx(full, abs=1e-8)
        for key in ("process_weighted", "zero_cross_process"):
            assert row[key] == pytest.approx(weighted, abs=1e-8)
    assert scores["totals"]["exp"]["mean_member_q"] == pytest.approx(1.185589803, abs=1e-8)
    assert scores["totals"]["exp"]["weighted_from_display_4dp"] == pytest.approx(1.140658683, abs=1e-8)
    record = json.loads((out / "release.json").read_text())
    selection = record["selection"]
    assert selection["selected"][25] == 33 and selection["selected"][1] == 10
    assert selection["history"][-1]["rejected"] == [15]
    assert [h["passing"] for h in selection["history"][-2:]] == [49, 50]
    assert record["grids"]["finite_values"] == 5497800
    assert record["costs"]["cpu_hours_lower_bound"] == pytest.approx(76.195087)
    assert record["curves"]["rows"] == 8414
    assert [p["increasing"] for p in record["curves"]["paired_xg"]] == [50, 50, 0, 0]
    second = tmp_path / "second"
    assert cli.main(args[:-1] + [str(second)]) == 0
    assert json.loads((second / "manifest.json").read_text())["inputs"] == result["inputs"]
    for artifact in result["artifacts"]:
        assert (second / artifact["path"]).read_bytes() == (out / artifact["path"]).read_bytes()


def test_faults_after_archive_authentication(archives):
    # Mutate only in-memory copies. A changed ZIP would exercise just the outer hash.
    with a.open_case(*archives) as (base, extra, _):
        axes, _, _ = a._points(base)
        ensemble = Ensemble(a.SET, 51, "replicas")
        with np.load(io.BytesIO(base.read(a.RUN + "ATLAS.npz")), allow_pickle=False) as z:
            data = dict(z)
        records = [json.loads(line) for line in base.read(a.RUN + "experiments.jsonl").splitlines()]
        with pytest.raises(ValueError, match="ATLAS: C_exp fingerprint"):
            a._checked_covariance("ATLAS", {"C_exp": data["C_t0"]},
                                  a.keyed(records, "experiment")["ATLAS"], "exp")
        original = a._read_predictions("ATLAS", data, axes["ATLAS"], ensemble)
        receipt = original.column_hashes()
        data["T_members"][:, [0, 1]] = data["T_members"][:, [1, 0]]
        changed = a._read_predictions("ATLAS", data, axes["ATLAS"], ensemble)
        assert np.array_equal(changed.native_mean, original.native_mean)
        with pytest.raises(ValueError, match="ATLAS: changed prediction column for member 1"):
            changed.verify_columns(receipt)
        data["point_id0"][0] += 1
        with pytest.raises(ValueError, match="ATLAS point 0"):
            a._read_predictions("ATLAS", data, axes["ATLAS"], ensemble)

        with np.load(io.BytesIO(base.read(a.F + "points.npz")), allow_pickle=False) as z:
            pts = dict(z)
        table = a.rows(base, a.F + "curves.csv")
        with pytest.raises(ValueError, match="curve axes"):
            release.check_curves(dict(pts, Q=pts["Q"][::-1]), table)
        with pytest.raises(ValueError, match="curve low"):
            release.check_curves(dict(pts, low=np.quantile(pts["members"], .1587, axis=0)), table)
        table[0]["central_xf"] = str(float(table[0]["central_xf"]) * 10)
        with pytest.raises(ValueError, match="central_xf"):
            release.check_curves(pts, table)

        pool = json.loads(base.read(a.F + "native/pool.json"))
        pool["passing"].append(15)
        with pytest.raises(ValueError, match="selection"):
            release.passing_candidates(pool)
