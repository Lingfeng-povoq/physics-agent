"""Analytic and native-interface coverage for ordered pp luminosities."""

import math

import pytest

from physics_agent.tools.lhapdf_derived import LHAPDFEnsemble, divide
from physics_agent.tools.pdf_derived import member_covariance
from physics_agent.tools.pdf_luminosity import (
    Luminosity, integrate_luminosity, integrate_product, qqbar_pairs, symmetric_pair,
)


def integrate(definition, xf, **kwargs):
    pytest.importorskip("scipy.integrate")
    return integrate_luminosity(definition, xf, **kwargs)


@pytest.mark.parametrize("pairs, factor", [
    (symmetric_pair(21, 21), 1),
    (symmetric_pair(2, -2), 2),
    (qqbar_pairs(range(1, 6)), 10),
    (((21, 2, .5), (2, 21, -2)), -1.5),
])
def test_flat_f_normalizations_and_counting(pairs, factor):
    definition = Luminosity(200, 20, pairs)
    result = integrate(definition, lambda pid, x, Q: x)
    expected = factor * 2 * math.log(10) / 200**2
    assert result["dL_dM2_GeV_minus2"] == pytest.approx(expected)
    assert result["dL_dM_GeV_minus1"] == pytest.approx(40 * expected)
    assert result["dL_dtau"] == pytest.approx(200**2 * expected)
    assert abs(result["xf_product_error_estimate"]) <= 1e-10


def test_ordered_pair_asymmetric_cut_and_independent_scale():
    lo, hi = -.3, .6
    d = Luminosity(100, 10, ((2, 21, -2),), Q_GeV=3, y_min=lo, y_max=hi)

    def xf(pid, x, q):
        assert q == 3
        return x if pid == 2 else 2

    direct = integrate(d, xf)
    swapped = integrate(Luminosity(100, 10, ((21, 2, -2),), Q_GeV=3, y_min=lo, y_max=hi), xf)
    assert direct["xf_product_integral"] == pytest.approx(-.4 * (math.exp(hi) - math.exp(lo)))
    assert swapped["xf_product_integral"] == pytest.approx(-.4 * (math.exp(-lo) - math.exp(-hi)))
    assert direct["xf_product_integral"] != pytest.approx(swapped["xf_product_integral"])


def test_physical_intersection_and_both_beam_knots():
    d = Luminosity(100, 10, ((21, 21, 1),), y_min=-100, y_max=.4)
    assert d.rapidity_bounds == (-math.log(10), .4)
    assert d.fractions(-d.Y) == pytest.approx((.01, 1))
    assert d.fractions(d.Y) == pytest.approx((1, .01))
    assert integrate(d, lambda *_: 1, x_knots=(.02, .05))["internal_breakpoints"] == 2
    with pytest.raises(ValueError, match="outside physical"):
        d.fractions(3)


@pytest.mark.parametrize("mass,limits", [(100, {}), (10, {"y_min": 3}), (10, {"y_min": 0, "y_max": 0})])
def test_empty_physical_range_never_evaluates_grid(mass, limits):
    d = Luminosity(100, mass, ((21, 21, 1),), **limits)

    def unexpected(*args):
        pytest.fail(f"Unexpected PDF evaluation {args}")

    result = integrate(d, unexpected)
    assert result["rapidity_bounds"] is None
    assert result["dL_dM2_GeV_minus2"] == result["dL_dM_GeV_minus1"] == result["dL_dtau"] == 0


@pytest.mark.parametrize("overrides", [
    {"sqrts_GeV": 0},
    {"mass_GeV": 101},
    {"mass_GeV": float("nan")},
    {"Q_GeV": -1},
    {"y_min": 2, "y_max": 1},
    {"pairs": ((0, 21, 1),)},
    {"pairs": ((21, 21, 1), (21, 21, -1))},
    {"pairs": ((21, 21, float("inf")),)},
    {"pairs": ()},
])
def test_invalid_definition(overrides):
    params = {"sqrts_GeV": 100, "mass_GeV": 10, "pairs": ((21, 21, 1),)}
    with pytest.raises(ValueError):
        Luminosity(**(params | overrides))


@pytest.mark.parametrize("flavours", [(), (2, 2), (0,), (-2,), (True,)])
def test_invalid_quark_lists(flavours):
    with pytest.raises(ValueError):
        qqbar_pairs(flavours)


def test_bad_quadrature_inputs_are_rejected():
    pytest.importorskip("scipy.integrate")
    d = Luminosity(100, 10, ((21, 21, 1),))
    with pytest.raises(ValueError, match="tolerances"):
        integrate_product(d, lambda *_: 1, epsrel=0)
    with pytest.raises(ValueError, match="x knot"):
        integrate_product(d, lambda *_: 1, x_knots=(0,))
    with pytest.raises(ValueError, match="finite"):
        integrate_product(d, lambda *_: math.nan)


@pytest.fixture
def native_grid(tmp_path):
    pytest.importorskip("scipy.integrate")
    lhapdf = pytest.importorskip("lhapdf")
    name = f"ToyLuminosity_{tmp_path.name}"
    data = tmp_path / name
    data.mkdir()
    (data / f"{name}.info").write_text(
        "SetDesc: Signed luminosity interface test\nNumMembers: 4\nErrorType: replicas\nDataVersion: 1\n"
        "Format: lhagrid1\nParticle: 2212\nFlavors: [-2, 2, 21]\n"
        "XMin: .001\nXMax: 1\nQMin: 1\nQMax: 100\n"
        "Interpolator: logcubic\nExtrapolator: nearest\nForcePositive: 1\n"
        "OrderQCD: 2\nAlphaS_Type: ipol\nAlphaS_OrderQCD: 2\n"
        "AlphaS_Qs: [1, 2, 10, 100]\nAlphaS_Vals: [.5, .4, .2, .1]\n"
    )
    for i, (antiquark, gluon) in enumerate(zip((-1, 0, -2, 3), (1, 2, 3, 4), strict=True)):
        path = data / f"{name}_{i:04d}.dat"
        kind = "central" if i == 0 else "replica"
        path.write_text(
            f"PdfType: {kind}\nFormat: lhagrid1\n"
            "---\n.001 .01 .1 1\n1 2 10 100\n-2 2 21\n" + f"{antiquark} 2 {gluon}\n" * 16 + "---\n"
        )
    original = lhapdf.paths()
    lhapdf.setPaths([str(tmp_path), *original])
    try:
        yield name
    finally:
        lhapdf.setPaths(original)


def test_native_ensemble_uses_same_member_and_correlated_ratios(native_grid):
    pdf = LHAPDFEnsemble(native_grid)
    pairs = symmetric_pair(21, 21)
    lo = pdf.luminosity(Luminosity(100, 10, pairs), backend="lhapdf")
    hi = pdf.luminosity(Luminosity(150, 10, pairs), backend="lhapdf")
    assert lo.members.values == pytest.approx([2 * math.log(10) * g*g / 100 for g in (1, 2, 3, 4)])
    result = divide(hi, lo)
    assert result.ratio.values == pytest.approx([math.log(15) / math.log(10)] * 4)
    assert result.ratio.as_observable().summary()["error"] == pytest.approx(0, abs=1e-14)
    assert member_covariance(lo.members, hi.members) > 0
    assert lo.as_dict()["convergence"][3]["dL_dtau"] == pytest.approx(100**2 * lo.members.values[3])
    assert lo.definition["negative_members"] == []


def test_native_checks_both_beam_x_ranges_without_clipping(native_grid):
    pdf = LHAPDFEnsemble(native_grid)
    # With positive rapidity the first beam is in range throughout. Only
    # the endpoint of the second beam lies below .001.
    d = Luminosity(1000, 10, ((21, 21, 1),), y_min=1, y_max=3)
    with pytest.raises(ValueError, match=r"beam_2 range"):
        pdf.luminosity(d)
    allowed = pdf.luminosity(d, extrapolation="native")
    assert allowed.definition["effective_rapidity_bounds"] == (1, 3)
    assert allowed.definition["x_outside_grid_members"] == [0, 1, 2, 3]
    assert allowed.convergence[0]["x_outside_grid_beams"] == ["beam_2"]
    assert allowed.convergence[0]["beam_x_ranges"]["beam_2"][0] < .001
    with pytest.raises(ValueError, match="Q extrapolation"):
        pdf.luminosity(Luminosity(100, 10, d.pairs, Q_GeV=.2), extrapolation="native")
    with pytest.raises(ValueError, match="Missing PDG IDs"):
        pdf.luminosity(Luminosity(100, 10, ((22, 21, 1),)))
    with pytest.raises(ValueError, match="No matching"):
        pdf.luminosity(Luminosity(100, 10, d.pairs, Q_GeV=9), backend="validphys")


def test_validphys_uses_bound_signed_members_without_positive_clamp(native_grid):
    validphys = pytest.importorskip("validphys")
    if validphys.__version__ != "4.1.6":
        pytest.skip("validphys route is audited for 4.1.6")
    d = Luminosity(100, 10, symmetric_pair(2, -2))
    signed = LHAPDFEnsemble(native_grid, positivity="signed").luminosity(d, backend="validphys")
    native = LHAPDFEnsemble(native_grid, positivity="native").luminosity(d, backend="validphys")
    assert signed.definition["validphys_channel"] == "uubar"
    assert signed.definition["negative_members"] == [0, 2]
    assert signed.definition["zero_members"] == [1]
    assert native.definition["zero_members"] == [0, 1, 2]
    assert signed.members.values == pytest.approx([4 * 2 * math.log(10) * v / 100 for v in (-1, 0, -2, 3)])
    with pytest.raises(ValueError, match="different ensembles"):
        divide(signed, native)
