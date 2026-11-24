"""Scientific-method tests: analytic integrals, ensemble rules, domain guards."""

import json
import math
from pathlib import Path

import pytest

from physics_agent.tools.pdf_moments import Moment, grid_x_knots, integrate_moment
from physics_agent.tools.pdf_statistics import ONE_SIGMA_CL, summarize_members
from physics_agent.workflows.moments import _check_group, load_moment_task, run_moments


def integrate(moment, xf=None, **kwargs):
    return integrate_moment(xf or (lambda pid, x, q: (4 if pid == 2 else 1)*x*(1-x)), moment,
                            x_knots=(.001, .1, 1), grid_x_min=.001, grid_x_max=1,
                            q_min=1, q_max=100, flavours=(2, -2, 21), **kwargs)


@pytest.mark.parametrize("order", [1, 2, 3, 1.5])
def test_moment_weight_and_log_jacobian(order):
    # f_u=4(1-x), f_ubar=(1-x): analytically known valence moments.
    moment = Moment({2: 1, -2: -1}, order, 10, .001, 1)
    expected = 3*((1-.001**order)/order - (1-.001**(order+1))/(order+1))
    result = integrate(moment)
    assert result["value"] == pytest.approx(expected, rel=1e-13)
    assert result["linear_simpson"] == pytest.approx(expected, abs=2e-9)
    assert result["outside_grid"] == 0


def test_signed_moment_and_partitioned_tails():
    moment = Moment({2: -1}, 2, 10, 1e-5, 1, "native", (1e-4, .1))
    result = integrate(moment, lambda pid, x, q: x)
    assert result["value"] == pytest.approx(-(1-1e-10)/2)
    assert result["below_grid"] == pytest.approx(-(.001**2-1e-10)/2)
    assert result["value"] == pytest.approx(result["in_grid"]+result["outside_grid"])
    assert result["cutoff_values"]["0.1"] == pytest.approx(-.495)


@pytest.mark.parametrize("moment,match", [
    (Moment({2: 1}, 2, 10, 1e-5, 1), "exceeds the grid"),
    (Moment({2: 1}, 2, .5, .001, 1), "Q is outside"),
    (Moment({22: 1}, 2, 10, .001, 1), "absent"),
])
def test_input_domain_is_not_silently_changed(moment, match):
    with pytest.raises(ValueError, match=match):
        integrate(moment)


@pytest.mark.parametrize("xmin", [0, -1e-5, 1, float("nan")])
def test_invalid_integration_ranges(xmin):
    with pytest.raises(ValueError):
        Moment({21: 1}, 2, 10, xmin, 1)


def test_nonfinite_evaluator_rejected():
    with pytest.raises(ValueError, match="Non-finite"):
        integrate(Moment({21: 1}, 2, 10, .001, 1), lambda *args: float("nan"))


def test_grid_reader_all_subgrids_and_truncation(tmp_path):
    path = tmp_path / "test.dat"
    path.write_text("PdfType: central\nFormat: lhagrid1\n---\n.001 .1 1\n1 2\n21\n" + "1\n"*6 +
                    "---\n.001 .2 1\n2 10\n21\n" + "1\n"*6 + "---\n")
    assert grid_x_knots(path) == (.001, .1, .2, 1)
    path.write_text(path.read_text()[:-6])
    with pytest.raises(ValueError):
        grid_x_knots(path)


def test_replica_spread_and_member0_are_distinct():
    result = summarize_members([99, 1, 2, 3], "replicas")
    assert result["central"] == 2
    assert result["error"] == 1  # sample spread, not 1/sqrt(3)
    assert result["member0"] == 99
    assert summarize_members([99, 1, 2, 3], "replicas", replica_ddof=0)["error"] == pytest.approx(math.sqrt(2/3))


def test_symmetric_hessian_and_native_cl():
    result = summarize_members([2, 5, -2], "symmhessian")
    assert result["central"] == 2
    assert result["error"] == 5
    result = summarize_members([2, 5, -2], "symmhessian", native_confidence_level=90)
    assert result["error"] == pytest.approx(5/1.6448536269514722)


def test_asymmetric_hessian_pairs():
    result = summarize_members([10, 13, 9, 12, 14], "hessian")
    assert result["error_plus"] == 5
    assert result["error_minus"] == 1
    assert result["error"] == pytest.approx(math.sqrt(5))


@pytest.mark.parametrize("values,kind,options", [
    ([1, 2, 3, 4], "hessian", {}),
    ([1, 2, float("nan")], "replicas", {}),
    ([1, 2, 3], "replicas+as", {}),
    ([1, 2, 3], "replicas", {"confidence_level": 90}),
    ([1, 2, 3], "replicas", {"replica_ddof": True}),
])
def test_unsupported_statistics_not_guessed(values, kind, options):
    with pytest.raises(ValueError):
        summarize_members(values, kind, **options)


def test_saved_photon_member_statistics_regression():
    fixture = json.loads((Path(__file__).parent / "fixtures/photon-moment-members.json").read_text())
    for group in fixture["groups"]:
        result = summarize_members(group["values"], group["error_type"])
        assert result["central"] == pytest.approx(group["central"], abs=1e-16, rel=0)
        assert result["error"] == pytest.approx(group["error"], abs=1e-16, rel=0)


def task():
    return {"schema_version": 1, "name": "analytic-test", "pdf_sets": [{"name": "Toy", "data_version": 1}],
            "moments": [{"name": "valence", "pdf": "Toy", "flavours": {"2": 1, "-2": -1}, "order": 1,
                         "scales_GeV": [10], "x_min": .001, "x_max": 1, "extrapolation": "error", "cutoffs": []}],
            "numerics": {"absolute_tolerance": 1e-7, "relative_tolerance": 0, "panels_per_decade": 8, "linear_panels": 32},
            "statistics": {"replica_ddof": 1, "confidence_level": ONE_SIGMA_CL}, "positivity": "signed"}


def test_contract_and_failed_run_record(tmp_path, monkeypatch):
    config = tmp_path / "task.json"
    original = task()
    config.write_text(json.dumps(original))
    assert load_moment_task(config) == original
    # Runtime failure must leave a failed manifest, not a numerical success.
    def missing(_):
        raise ImportError("test: native provider unavailable")
    monkeypatch.setattr("physics_agent.workflows.moments.importlib.import_module", missing)
    manifest, code = run_moments(config, tmp_path / "result")
    assert code == 2 and manifest["status"] == "failed"
    assert manifest["reference_validation"] == "not_assessed"
    assert (tmp_path / "result/error.json").is_file()
    with pytest.raises(FileExistsError):
        run_moments(config, tmp_path / "result")
    original["numerics"]["silently_ignored_typo"] = 1
    config.write_text(json.dumps(original))
    with pytest.raises(ValueError):
        load_moment_task(config)


def test_large_tail_and_member_sumrule_failure_are_retained():
    values = [1, .999, 1.001]
    results = [{"value": v, "outside_grid": 1e-3, "quadrature_error_estimate": 1e-12,
                "segment_absolute_error_sum": 2e-12, "cutoff_values": {}} for v in values]
    summary = summarize_members(values, "symmhessian")
    variants = {k: dict(summary) for k in ("value", "gauss4", "linear_simpson", "in_grid")}
    variants["in_grid"]["central"] -= 1e-3
    class Native:
        central = summary["central"]
        errsymm = errplus = errminus = summary["error"]
    class Set:
        def uncertainty(self, *args):
            return Native()
    item = dict(task()["moments"][0], tail_budget=1e-7, physical_check={"target": 1, "atol": 5e-4})
    result = _check_group(item, 10, results, variants, task(), Set())
    assert result["numerical"]["passed"]
    assert result["native_statistics"]["passed"]
    assert not result["tail"]["passed"]
    assert result["physical"]["central_passed"]
    assert not result["physical"]["passed"]
    assert result["physical"]["failed_members"] == [1, 2]


def test_native_signed_policy_and_completed_run(tmp_path):
    """Optional native test of a deliberate negative constant-xf toy grid.

    This verifies the binding's lazy ForcePositive handling, not a physical PDF.
    """
    pytest.importorskip("lhapdf")
    name = "ToySignedMomentTest"
    data = tmp_path / "data" / name
    data.mkdir(parents=True)
    (data / f"{name}.info").write_text(
        "SetDesc: Numerical test only\nNumMembers: 3\nErrorType: replicas\nDataVersion: 1\n"
        "Format: lhagrid1\nFlavors: [21]\nXMin: .001\nXMax: 1\nQMin: 1\nQMax: 100\n"
        "Interpolator: logcubic\nExtrapolator: continuation\nForcePositive: 1\n"
        "OrderQCD: 2\nAlphaS_Type: ipol\nAlphaS_OrderQCD: 2\n"
        "AlphaS_Qs: [1, 2, 10, 100]\nAlphaS_Vals: [.5, .4, .2, .1]\n")
    for member in range(3):
        member_type = "central" if member == 0 else "replica"
        (data / f"{name}_{member:04d}.dat").write_text(
            f"PdfType: {member_type}\nFormat: lhagrid1\n---\n.001 .01 .1 1\n1 2 10 100\n21\n" +
            f"{-1-member}\n"*16 + "---\n")
    config = task()
    config["pdf_sets"][0]["name"] = name
    config["moments"][0].update(pdf=name, flavours={"21": 1}, order=2)
    path = tmp_path / "task.json"
    for policy, expected in (("native", 0), ("signed", -2.5*.999)):
        config["positivity"] = policy
        path.write_text(json.dumps(config))
        manifest, code = run_moments(path, tmp_path / policy, [data.parent])
        assert code == 0, manifest
        assert manifest["status"] == "completed"
        assert manifest["requested_checks_passed"]
        summary = json.loads((tmp_path / policy / "summary.json").read_text())[0]
        assert summary["value"]["central"] == pytest.approx(expected, abs=1e-12)
    (data / f"{name}_0000.dat").write_text("PdfType: central\nFormat: unsupported-test-format\n")
    manifest, code = run_moments(path, tmp_path / "invalid-grid", [data.parent])
    assert code == 2 and manifest["status"] == "failed"

