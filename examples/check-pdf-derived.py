"""Offline all-member scientific verification against LHAPDF and QUADPACK."""

import argparse
import csv
import json
import math
from pathlib import Path
import platform

import lhapdf
import numpy as np
import scipy
from scipy.integrate import quad

from physics_agent.tools.lhapdf_derived import LHAPDFEnsemble, divide
from physics_agent.tools.pdf_derived import (
    MemberValues, member_correlation, member_covariance, replica_quantiles,
)
from physics_agent.tools.pdf_moments import Moment, grid_x_knots

REPLICA = "NNPDF31_nnlo_as_0118"
INDEPENDENT = "NNPDF40_nnlo_as_01180"
HESSIAN = "LUXqed17_plus_PDF4LHC15_nnlo_100"
STRANGE = {3: 1, -3: 1}
LIGHT = {-2: 1, -1: 1}
TOLERANCES = {
    "point": {"atol": 5e-14, "rtol": 5e-13},
    "moment": {"atol": 5e-12, "rtol": 5e-10},
    "moment_ratio": {"atol": 5e-11, "rtol": 5e-9},
    "convergence": {"atol": 1e-8, "rtol": 1e-7},
    "statistics": {"atol": 1e-13, "rtol": 1e-9},
}
QUADPACK_TOLERANCES = {"epsabs": 1e-12, "epsrel": 1e-12}
QUADPACK_ERROR_MAX = 5e-12


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def check(actual, expected, tolerance):
    actual, expected = np.atleast_1d(actual), np.atleast_1d(expected)
    if actual.shape != expected.shape:
        raise ValueError(f"Shape mismatch: {actual.shape} vs {expected.shape}")
    np.testing.assert_allclose(actual, expected, **TOLERANCES[tolerance])
    diff = np.abs(actual - expected)
    return {
        "max_abs": float(max(diff)),
        "worst_index": int(np.argmax(diff)),
        "max_tolerance_fraction": float(max(
            diff / (TOLERANCES[tolerance]["atol"] + TOLERANCES[tolerance]["rtol"] * abs(expected))
        )),
    }


def native_signed(name, member):
    pdf = lhapdf.mkPDF(name, member)
    pdf.info().set_entry("ForcePositive", 0)
    return pdf


def reference_point(pdf, definition):
    x, q = definition["x"], definition["Q_GeV"]
    assert pdf.inRangeXQ(x, q)
    divisor = x if definition["convention"] == "f" else 1
    return sum(c * (pdf.xfxQ(pid, x, q) / divisor)
               for pid, c in definition["coefficients"].items())


def reference_moment(pdf, definition, knots):
    q, lower, upper = definition["Q_GeV"], definition["x_min"], definition["x_max"]
    assert pdf.inRangeXQ(lower, q) and pdf.inRangeXQ(upper, q)

    def integrand(x):
        return x ** (definition["order"] - 1) * sum(
            c * pdf.xfxQ(pid, x, q) / x for pid, c in definition["coefficients"].items()
        )

    # QUADPACK's adaptive Gauss–Kronrod in linear x. The only shared
    # integration input is the physical list of interpolation knots.
    points = [x for x in knots if lower < x < upper]
    return quad(integrand, lower, upper, points=points, limit=4 * (len(points) + 1),
                **QUADPACK_TOLERANCES)


def native_statistics(values, name, confidence_level=None):
    summary = values.summary(confidence_level=confidence_level)
    native = lhapdf.getPDFSet(name).uncertainty(list(values.values), summary["confidence_level"])
    fields = (("central", "central"), ("error", "errsymm"), ("error_plus", "errplus"), ("error_minus", "errminus"))
    comparisons = {local: check(summary[local], getattr(native, upstream), "statistics")
                   for local, upstream in fields}
    return {"summary": summary, "lhapdf_differences": comparisons}


def verify_ratio(out, label, result, name, *, confidence_level=None):
    record = result.as_dict()
    numerator, denominator = (record[k] for k in ("numerator", "denominator"))
    integral = numerator["definition"]["kind"] == "mellin_moment"
    comparisons = {}
    arrays, errors = {}, {}
    for side, operand in (("numerator", numerator), ("denominator", denominator)):
        ref, estimated_error = [], []
        actual = result.numerator if side == "numerator" else result.denominator
        for member in actual.members.as_dict():
            pdf = native_signed(name, member)
            if integral:
                grid = operand["provenance"]["member_files"][member]["path"]
                value, error = reference_moment(pdf, operand["definition"], grid_x_knots(grid))
                estimated_error.append(error)
            else:
                value = reference_point(pdf, operand["definition"])
            ref.append(value)
        arrays[side], errors[side] = np.array(ref), estimated_error
        comparisons[side] = check(actual.members.values, ref, "moment" if integral else "point")
        if integral:
            absolute = np.array([r["segment_absolute_error_sum"] for r in actual.convergence])
            tol = TOLERANCES["convergence"]
            assert all(absolute <= tol["atol"] + tol["rtol"] * abs(np.array(actual.members.values)))
            assert max(estimated_error) <= QUADPACK_ERROR_MAX
            comparisons[side]["convergence"] = {
                "max_segment_absolute_error_sum": float(absolute.max()),
                "max_abs_gauss4_shift": max(abs(r["gauss4_shift"]) for r in actual.convergence),
                "max_abs_simpson_shift": max(abs(r["linear_shift"]) for r in actual.convergence),
                "max_quadpack_error_estimate": max(estimated_error),
                "segments_range": [min(r["segments"] for r in actual.convergence),
                                   max(r["segments"] for r in actual.convergence)],
                "nonzero_external_contributions": sum(r["outside_grid"] != 0 for r in actual.convergence),
            }
    assert result.ratio.complete
    assert not result.ratio.zero_denominator_members and not result.ratio.near_zero_denominator_members
    ratio_reference = arrays["numerator"] / arrays["denominator"]
    comparisons["ratio"] = check(result.ratio.values, ratio_reference, "moment_ratio" if integral else "point")
    statistics = native_statistics(result.ratio.as_observable(), name, confidence_level)
    write_json(out / f"{label}.json", record)
    fields = ["member", "numerator", "denominator", "ratio", "reference_numerator", "reference_denominator",
              "reference_ratio", "numerator_delta", "denominator_delta", "ratio_delta"]
    if integral:
        fields += ["reference_numerator_error", "reference_denominator_error"]
    with (out / f"{label}-members.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for i, (n, d, r) in enumerate(zip(result.numerator.members.values, result.denominator.members.values,
                                         result.ratio.values, strict=True)):
            row = [i, n, d, r, arrays["numerator"][i], arrays["denominator"][i], ratio_reference[i],
                   n-arrays["numerator"][i], d-arrays["denominator"][i], r-ratio_reference[i]]
            if integral:
                row += [errors["numerator"][i], errors["denominator"][i]]
            writer.writerow(row)
    return {"definition": {side: record[side]["definition"] for side in ("numerator", "denominator")},
            "ensemble": record["ensemble"], "diagnostics": record["diagnostics"],
            "comparisons": comparisons, "statistics": statistics}


def expect_rejection(function, *args, match, **kwargs):
    try:
        function(*args, **kwargs)
    except ValueError as exc:
        assert match in str(exc), str(exc)
        return str(exc)
    raise AssertionError(f"Expected rejection containing {match!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-path", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    lhapdf.setPaths([str(path.resolve()) for path in args.pdf_path] + lhapdf.paths())
    lhapdf.setVerbosity(0)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "versions": {"python": platform.python_version(), "lhapdf": lhapdf.version(),
                     "numpy": np.__version__, "scipy": scipy.__version__},
        "tolerances": TOLERANCES,
        "quadpack": {**QUADPACK_TOLERANCES, "max_error_estimate": QUADPACK_ERROR_MAX},
    }
    write_json(args.output / "preflight.json", report)

    replica = LHAPDFEnsemble(REPLICA, data_version=1)
    point = replica.point_ratio(STRANGE, LIGHT, .02, 2, convention="xf",
                                denominator_rtol=1e-8, extreme_abs=10)
    finite = replica.moment_ratio(
        Moment(STRANGE, 2, 2, 1e-4, .8),
        Moment(LIGHT, 2, 2, 1e-4, .8),
        denominator_rtol=1e-8, extreme_abs=10,
    )
    mixed = replica.moment_ratio(
        Moment({21: 1}, 2.5, 10, .01, .7),
        Moment({2: 1, -2: -1}, 1, 12, .02, .9),
        denominator_rtol=1e-8, extreme_abs=10,
    )
    hessian = LHAPDFEnsemble(HESSIAN, data_version=10001)
    other = hessian.point_ratio({21: 1}, {2: 2, -2: -1, 1: 1}, .12, 91.2, convention="f",
                                denominator_rtol=1e-8, extreme_abs=10)
    report["cases"] = {
        "strange-point": verify_ratio(args.output, "strange-point", point, REPLICA),
        "strange-moment": verify_ratio(args.output, "strange-moment", finite, REPLICA),
        "mixed-moment": verify_ratio(args.output, "mixed-moment", mixed, REPLICA),
        "gluon-point": verify_ratio(args.output, "gluon-point", other, HESSIAN, confidence_level=90),
    }

    a, b = point.ratio.as_observable(), finite.ratio.as_observable()
    an, bn = a.values[1:], b.values[1:]
    p = replica_quantiles(a)
    rep = {
        "covariance": member_covariance(a, b),
        "correlation": member_correlation(a, b),
        "quantiles": p,
        "quantile_comparison": check(list(p.values()), np.quantile(an, list(p)), "statistics"),
        "mean_comparison": check(a.summary()["central"], np.mean(an), "statistics"),
        "sample_std_comparison": check(a.summary()["error"], np.std(an, ddof=1), "statistics"),
        "population_std_comparison": check(a.summary(replica_ddof=0)["error"], np.std(an), "statistics"),
    }
    rep["covariance_comparison"] = check(rep["covariance"], np.cov(an, bn, ddof=1)[0, 1], "statistics")
    rep["correlation_comparison"] = check(rep["correlation"], np.corrcoef(an, bn)[0, 1], "statistics")

    c, d = other.ratio.as_observable(), other.denominator.members
    native = lhapdf.getPDFSet(HESSIAN)
    hc = {"covariance_at_90": member_covariance(c, d, confidence_level=90),
          "correlation": member_correlation(c, d)}
    native_correlation = native.correlation(list(c.values), list(d.values))
    native_covariance = native_correlation * math.prod(native.uncertainty(list(z.values), 90).errsymm for z in (c, d))
    hc["covariance_comparison"] = check(hc["covariance_at_90"], native_covariance, "statistics")
    hc["correlation_comparison"] = check(hc["correlation"], native_correlation, "statistics")
    report["paired_statistics"] = {"replicas": rep, "symmhessian": hc}

    unrelated = LHAPDFEnsemble(INDEPENDENT, data_version=1).point(LIGHT, .02, 2)
    assert (unrelated.members.ensemble.size == a.ensemble.size and
            unrelated.members.ensemble.error_type == a.ensemble.error_type)
    write_json(args.output / "independent-input.json", unrelated.as_dict())
    report["rejections"] = {
        "independent_ratio": expect_rejection(divide, point.numerator, unrelated, match="different ensembles"),
        "independent_covariance": expect_rejection(member_covariance, a, unrelated.members, match="different ensembles"),
        "incomplete_axis": expect_rejection(MemberValues, a.ensemble, {0: 1}, match="complete set"),
        "missing_flavour": expect_rejection(replica.point, {999999: 1}, .02, 2, match="flavours are absent"),
        "undeclared_x": expect_rejection(replica.point, LIGHT, 1e-10, 2, match="explicitly select native"),
        "q_extrapolation": expect_rejection(replica.point, LIGHT, .02, 1, extrapolation="native", match="Q extrapolation"),
        "hessian_quantile": expect_rejection(replica_quantiles, c, match="only for unweighted replicas"),
    }
    report["status"] = "passed"
    write_json(args.output / "validation.json", report)


if __name__ == "__main__":
    main()
