import json

import pytest

from physics_agent.tools.lhapdf_derived import LHAPDFEnsemble, divide
from physics_agent.tools.pdf_derived import Ensemble, MemberValues, member_correlation, member_covariance
from physics_agent.tools.pdf_moments import Moment


@pytest.fixture
def local_grid(tmp_path):
    lhapdf = pytest.importorskip("lhapdf")
    name = f"ToyDerived_{tmp_path.name}"
    data = tmp_path / name
    data.mkdir()
    (data / f"{name}.info").write_text(
        "SetDesc: Numerical test only\nNumMembers: 4\nErrorType: replicas\nDataVersion: 1\n"
        "Format: lhagrid1\nFlavors: [1, 21]\nXMin: .001\nXMax: 1\nQMin: 1\nQMax: 100\n"
        "Interpolator: logcubic\nExtrapolator: nearest\nForcePositive: 1\n"
        "OrderQCD: 2\nAlphaS_Type: ipol\nAlphaS_OrderQCD: 2\n"
        "AlphaS_Qs: [1, 2, 10, 100]\nAlphaS_Vals: [.5, .4, .2, .1]\n"
    )
    members = []
    for i, d in enumerate((0, -2, 1e-12, 2)):
        path = data / f"{name}_{i:04d}.dat"
        path.write_text(
            f"PdfType: {'central' if i == 0 else 'replica'}\nFormat: lhagrid1\n"
            "---\n.001 .01 .1 1\n1 2 10 100\n1 21\n" + f"{d} 3\n" * 16 + "---\n"
        )
        members.append(path)
    old_paths = lhapdf.paths()
    lhapdf.setPaths([str(tmp_path), *old_paths])
    try:
        yield name, members
    finally:
        lhapdf.setPaths(old_paths)


def test_native_ratio_retains_undefined_signed_and_extreme_members(local_grid):
    name, paths = local_grid
    signed = LHAPDFEnsemble(name, data_version=1)
    result = signed.point_ratio({21: 1}, {1: 1}, .04, 2, denominator_rtol=1e-8, extreme_abs=1e9)
    r = result.ratio
    assert r.as_dict() == {0: None, 1: -1.5, 2: 3e12, 3: 1.5}
    assert r.zero_denominator_members == (0,)
    assert r.negative_denominator_members == (1,)
    assert r.near_zero_denominator_members == (2,)
    assert r.denominator_has_both_signs
    with pytest.raises(ValueError, match="undefined"):
        r.as_observable()
    data = json.loads(json.dumps(result.as_dict(), allow_nan=False))
    assert data["numerator"]["members"]["0"] == 3
    assert data["denominator"]["members"]["1"] == -2
    assert data["members"]["0"] is None
    assert data["diagnostics"]["max_abs_ratio_members"] == [2]
    assert data["diagnostics"]["extreme_ratio_members"] == [2]
    assert data["numerator"]["provenance"]["member_files"]["3"]["path"] == str(paths[-1])

    native = LHAPDFEnsemble(name, positivity="native")
    assert native.point({1: 1}, .04, 2).members.values[1] == 0
    assert signed.point({1: 1}, .04, 2, convention="f").members.values[1] == -50
    with pytest.raises(ValueError, match="different ensembles"):
        divide(result.numerator, native.point({21: 1}, .04, 2))
    same = LHAPDFEnsemble(name)
    assert same.ensemble == signed.ensemble


def test_native_range_policies_and_incomplete_member_files(local_grid):
    name, paths = local_grid
    pdf = LHAPDFEnsemble(name)
    with pytest.raises(ValueError, match="flavours are absent"):
        pdf.point({999: 1}, .1, 2)
    with pytest.raises(ValueError, match="explicitly select native"):
        pdf.point({21: 1}, .0001, 2)
    with pytest.raises(ValueError, match="Q extrapolation"):
        pdf.point({21: 1}, .1, .5, extrapolation="native")
    with pytest.raises(ValueError, match="explicitly select native"):
        pdf.moment(Moment({21: 1}, 2, 2, .0001, .1))
    continued = pdf.point({21: 1}, .0001, 2, extrapolation="native")
    assert continued.definition["x_outside_grid_members"] == [0, 1, 2, 3]
    assert continued.members.values == (3, 3, 3, 3)
    moment = pdf.moment(Moment({21: 1}, 2, 2, .0001, .1, extrapolation="native"))
    assert moment.members.values == pytest.approx([3 * (.1 - .0001)] * 4)
    assert moment.convergence[3]["outside_grid"] == pytest.approx(3 * (.001 - .0001))

    paths[-1].unlink()
    with pytest.raises(FileNotFoundError, match="0003.dat"):
        LHAPDFEnsemble(name)
    with pytest.raises(ValueError, match="complete set"):
        MemberValues(pdf.ensemble, {0: 3, 1: 3, 2: 3})
    info = paths[0].parent / f"{name}.info"
    info.write_text(info.read_text().replace("NumMembers: 4", "NumMembers: 3"))
    with pytest.raises(ValueError, match="metadata changed"):
        LHAPDFEnsemble(name)


@pytest.mark.parametrize("method,a,b", [
    ("symmhessian", [10, 12, 9], [5, 8, 9]),
    ("hessian", [10, 12, 8, 9, 11], [5, 8, 2, 9, 1]),
])
def test_hessian_covariance_uses_eigenvectors_and_cl(method, a, b):
    ensemble = Ensemble("test", len(a), method, 90)
    first = MemberValues(ensemble, dict(enumerate(a)))
    second = MemberValues(ensemble, dict(enumerate(b)))
    assert member_covariance(first, second, confidence_level=90) == pytest.approx(2)
    assert member_covariance(first, first) == pytest.approx(first.summary()["error"] ** 2)
    assert member_correlation(first, second) == pytest.approx(2 / (5 ** .5 * 5))
    flat = MemberValues(ensemble, dict.fromkeys(range(len(a)), 1))
    assert member_correlation(flat, second) is None
