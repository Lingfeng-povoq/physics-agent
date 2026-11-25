"""Verify native parton luminosities using frozen T1 and direct x1 integration."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import resource
import time
import warnings

import lhapdf
import numpy as np
import scipy
import validphys
from scipy.integrate import IntegrationWarning, quad
from validphys.core import PDF
from validphys.pdfgrids import lumigrid1d
from validphys.gridvalues import QUARK_FLAVOURS

from physics_agent.tools.lhapdf_derived import LHAPDFEnsemble, divide
from physics_agent.tools.pdf_luminosity import Luminosity, qqbar_pairs, symmetric_pair
from physics_agent.tools.pdf_moments import grid_x_knots


TOLERANCES = {
    "t1_lumi": {"atol": 2e-20, "rtol": 5e-8},
    "t1_ratio": {"atol": 2e-7, "rtol": 2e-6},
    "validphys_integrand": {"atol": 2e-20, "rtol": 5e-11},
    "validphys_lumigrid1d": {"atol": 1.5e-8, "rtol": 5e-4},
    "x1": {"atol": 2e-20, "rtol": 5e-8},
    "stats": {"atol": 2e-18, "rtol": 1e-12},
}
QUADRATURE = {"epsabs": 1e-11, "epsrel": 1e-8}
REFERENCE_EPS = {"epsabs": 2e-22, "epsrel": 5e-11}  # dL/dM² in GeV^-2
DENOMINATOR_RTOL = 0.02
EXTREME_ABS = 10


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def sha256(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def compare(actual, reference, label):
    actual, reference = np.array(actual), np.array(reference)
    if actual.shape != reference.shape:
        raise ValueError(f"Comparison shapes differ: {actual.shape} and {reference.shape}")
    tol = TOLERANCES[label]
    np.testing.assert_allclose(actual, reference, **tol, equal_nan=False)
    error = abs(actual - reference)
    nonzero = reference != 0
    return {
        "max_abs": float(np.max(error)),
        "max_abs_member": int(np.argmax(error)),
        "max_rel_nonzero": float(np.max(error[nonzero] / abs(reference[nonzero]))) if nonzero.any() else None,
        "max_tolerance_fraction": float(np.max(error / (tol["atol"] + tol["rtol"] * abs(reference)))),
    }


def reference_inputs(study, masses):
    run = study / "run-004"
    input_receipts = json.loads((run / "input_receipts.json").read_text())
    pins = {Path(r["path"]).name: r["sha256"] for r in input_receipts["paths"]}
    reference = {}
    with (run / "members.csv").open() as stream:
        for r in csv.DictReader(stream):
            mass = float(r["mass_gev"])
            if mass not in masses:
                continue
            key = (r["pdf_set"], mass, r["channel"])
            member = int(r["member"])
            rows = reference.setdefault(key, {})
            if member in rows:
                raise ValueError(f"Duplicate frozen reference row {key}/{member}")
            rows[member] = [float(r[key]) for key in ("lumi13_gev_minus2", "lumi14_gev_minus2", "ratio_14_over_13")]
    hashes = {str(path): sha256(path) for path in (study / "study.json", run / "input_receipts.json",
                                                  run / "members.csv", run / "tail_check.json")}
    return reference, pins, hashes


def check_pins(observable, pins):
    provenance = observable.provenance
    for info in (provenance["set_file"], *provenance["member_files"].values()):
        assert pins[Path(info["path"]).name] == info["sha256"], info["path"]
    assert all(meta["effective_force_positive"] == 0 for meta in provenance["member_settings"])


def t1(out, study, full_scan):
    spec = json.loads((study / "study.json").read_text())
    frozen_tail = json.loads((study / "run-004/tail_check.json").read_text())
    assert (spec["beams"] == [2212, 2212] and spec["energies_gev"] == [13000, 14000]
            and spec["factorization_scale"] == "M" and spec["rapidity_cut"] is None
            and spec["qqbar_beam_orderings"] == 2 and spec["replica_ddof"] == 1
            and spec["channels"] == ["gg", "qqbar"])
    anchors = set(spec["anchor_masses_gev"])
    extra = {spec["mass_limits_gev"][0], frozen_tail["mass_gev"]}
    masses = anchors | extra
    if full_scan:
        masses.update(np.geomspace(*spec["mass_limits_gev"], spec["log_mass_grid_size"]))
    reference, pins, hashes = reference_inputs(study, masses)
    channels = {"gg": symmetric_pair(21, 21), "qqbar": qqbar_pairs(spec["qqbar_abs_pids"])}
    groups = []
    fields = [
        "set", "channel", "mass_GeV", "member", "lumi13", "lumi14", "ratio",
        "reference13", "reference14", "reference_ratio", "delta13", "delta14", "delta_ratio",
        "lumi13_abs_quadrature_error", "lumi14_abs_quadrature_error", "near_zero_denominator", "extreme_ratio",
    ]
    with (out / "t1-members.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for entry in spec["sets"]:
            name = entry["name"]
            pdf = LHAPDFEnsemble(name, data_version=entry["data_version"], positivity="signed")
            assert pdf.ensemble.size - 1 == spec["replica_ids"][-1]
            saved_provenance = False
            for mass in sorted(masses):
                for channel, pairs in channels.items():
                    # The two supplementary nodes test the lower endpoint and the known qqbar instability.
                    if not full_scan and mass == frozen_tail["mass_gev"] and (
                            name != frozen_tail["pdf_set"] or channel != frozen_tail["channel"]):
                        continue
                    started = time.monotonic()
                    low, high = (pdf.luminosity(Luminosity(energy, mass, pairs), **QUADRATURE)
                                 for energy in spec["energies_gev"])
                    assert low.definition["backend"] == high.definition["backend"] == (
                        "validphys" if channel == "gg" else "lhapdf")
                    if not saved_provenance:
                        check_pins(low, pins)
                        write_json(out / f"{name}-inputs.json", low.provenance)
                        saved_provenance = True
                    ratio = divide(high, low, denominator_rtol=DENOMINATOR_RTOL, extreme_abs=EXTREME_ABS)
                    assert ratio.ratio.complete
                    n = pdf.ensemble.size
                    frozen = reference[(name, mass, channel)]
                    assert set(frozen) == set(range(n))
                    frozen = np.array([frozen[i] for i in range(n)]).T
                    current = np.array([low.members.values, high.members.values, ratio.ratio.values])
                    errors = [compare(current[i], frozen[i], kind) for i, kind in
                              enumerate(("t1_lumi", "t1_lumi", "t1_ratio"))]
                    assert np.array_equal(current[:2] < 0, frozen[:2] < 0)
                    summary = ratio.ratio.as_observable().summary(replica_ddof=1)
                    stats = compare(
                        [summary["central"], summary["error"]],
                        [np.mean(current[2, 1:]), np.std(current[2, 1:], ddof=1)], "stats",
                    )
                    data = ratio.as_dict()["diagnostics"]
                    assert len(data["zero_denominator_members"]) == 0
                    near = data["near_zero_denominator_members"]
                    extreme = data["extreme_ratio_members"]
                    assert low.convergence and high.convergence
                    for i in range(n):
                        writer.writerow([
                            name, channel, mass, i, *current[:, i], *frozen[:, i], *(current - frozen)[:, i],
                            low.convergence[i]["normalized_absolute_error_estimate"],
                            high.convergence[i]["normalized_absolute_error_estimate"], i in near, i in extreme,
                        ])
                    stream.flush()
                    group = {
                        "set": name, "ensemble": pdf.ensemble.identity,
                        "channel": channel, "mass_GeV": mass, "members": n,
                        "seconds": time.monotonic() - started,
                        "definitions": [low.definition, high.definition],
                        "lumi13": errors[0], "lumi14": errors[1], "ratio": errors[2],
                        "ratio_summary": summary, "numpy_ratio_stats": stats,
                        "luminosity_summary": [low.members.summary(), high.members.summary()],
                        "ratio_diagnostics": data,
                        "negative13": low.definition["negative_members"], "negative14": high.definition["negative_members"],
                        "minimum_denominator_abs_error": max(
                            abs(current[0, i] - frozen[0, i]) for i in data["min_abs_denominator_members"]),
                        "max_quadrature_abs": [
                            max(r["normalized_absolute_error_estimate"] for r in result.convergence)
                            for result in (low, high)],
                        "max_xf_quadrature_error_fraction": [
                            max(r["xf_product_error_estimate"] /
                                max(QUADRATURE["epsabs"], QUADRATURE["epsrel"] * abs(r["xf_product_integral"]))
                                for r in result.convergence)
                            for result in (low, high)],
                    }
                    groups.append(group)
                    print(name, mass, channel, low.definition["backend"], f'{group["seconds"]:.2f}s', flush=True)
                    if name == frozen_tail["pdf_set"] and channel == frozen_tail["channel"] and (
                            mass == frozen_tail["mass_gev"] or mass == max(anchors)):
                        assert near and extreme and low.definition["negative_members"]
                        if mass == frozen_tail["mass_gev"]:
                            assert frozen_tail["member"] in near and frozen_tail["member"] in extreme
    assert all(sha256(Path(path)) == digest for path, digest in hashes.items())
    return {"groups": groups, "reference_files": hashes, "anchor_masses": sorted(anchors),
            "supplementary_masses": sorted(extra), "full_scan": full_scan}


def direct_x1(pdf, definition, grid_path):
    # Independent variables and normalization: f(x1) f(tau/x1) dx1/(s*x1).
    tau = (definition.mass_GeV / definition.sqrts_GeV) ** 2
    s = definition.sqrts_GeV ** 2
    base = math.sqrt(tau)
    lo = tau if definition.y_min is None else max(tau, base * math.exp(definition.y_min))
    hi = 1 if definition.y_max is None else min(1, base * math.exp(definition.y_max))
    knots = grid_x_knots(grid_path)
    points = sorted({t for knot in knots for t in (knot, tau / knot) if lo < t < hi})
    q = definition.Q_GeV

    def integrand(x):
        xx = tau / x
        a, b = pdf.xfxQ(x, q), pdf.xfxQ(xx, q)
        return math.fsum(w * (a[i] / x) * (b[j] / xx)
                         for i, j, w in definition.pairs if w) / (s * x)

    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        return quad(integrand, lo, hi, points=points, limit=3 * len(points) + 50, **REFERENCE_EPS)


def native_and_x1(out):
    name = "NNPDF31_nnlo_as_0118"
    pdf = LHAPDFEnsemble(name, data_version=1, positivity="signed")
    native_pdf = PDF(name)
    raw_members = native_pdf.load().members
    assert [p.memberID for p in raw_members] == list(range(pdf.ensemble.size))
    assert {int(p.info().get_entry("ForcePositive", 0)) for p in raw_members} == {0}
    assert set(QUARK_FLAVOURS) == set(range(-6, 0)) | set(range(1, 7))
    cases = [
        ("gg", Luminosity(13000, 125, symmetric_pair(21, 21)), None),
        ("uubar", Luminosity(14000, 500, symmetric_pair(2, -2), y_min=-1.2, y_max=1.2), 1.2),
        ("five-flavour", Luminosity(13000, 4000, qqbar_pairs((1, 2, 3, 4, 5))), None),
        ("asymmetric-weighted", Luminosity(14000, 800, ((21, 2, 1), (3, -1, -.35), (2, 21, .4)),
                                           Q_GeV=130, y_min=-.8, y_max=.25), None),
    ]
    evidence = {}
    with (out / "native-x1-members.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "member", "lumi_dM2", "reference_x1", "quadpack_estimate", "delta",
                         "validphys_lumigrid1d", "lhapdf_backend"])
        for label, definition, y_cut in cases:
            started = time.monotonic()
            obs = pdf.luminosity(definition, **QUADRATURE)
            assert set(o["effective_force_positive"] for o in obs.provenance["member_settings"]) == {0}
            m = definition.mass_GeV
            refs = [direct_x1(p, definition, obs.provenance["member_files"][i]["path"])
                    for i, p in enumerate(raw_members)]
            ref, errors = map(np.array, zip(*refs, strict=True))
            comparison = {
                "x1": compare(obs.members.values, ref, "x1"),
                "x1_max_abs_estimate": float(max(errors)),
                "normalized_abs_estimate": max(r["normalized_absolute_error_estimate"] for r in obs.convergence),
                "definition": obs.definition,
            }
            if label in ("gg", "uubar"):
                assert obs.definition["validphys_channel"] == label
                direct = pdf.luminosity(definition, backend="lhapdf", **QUADRATURE)
                grid = lumigrid1d(native_pdf, label, definition.sqrts_GeV, y_cut=y_cut,
                                  nbins_m=2, mxmin=m, mxmax=m + 1, scale="linear")
                assert grid.m[0] == m
                upstream = grid.grid_values.data[:, 0]
                comparison["validphys_lumigrid1d"] = compare(obs.members.values, upstream, "validphys_lumigrid1d")
                comparison["validphys_integrand"] = compare(obs.members.values, direct.members.values,
                                                           "validphys_integrand")
                direct_values = direct.members.values
            else:
                assert obs.definition["backend"] == "lhapdf"
                upstream, direct_values = [None] * len(ref), [None] * len(ref)
            if label == "asymmetric-weighted":
                dm = pdf.luminosity(definition, normalization="dL_dM", **QUADRATURE)
                dtau = pdf.luminosity(definition, normalization="dL_dtau", **QUADRATURE)
                comparison["dL_dM_independent_jacobian"] = compare(
                    np.array(dm.members.values) / (2 * m), ref, "x1")
                comparison["dL_dtau_independent_jacobian"] = compare(
                    np.array(dtau.members.values) / definition.sqrts_GeV**2, ref, "x1")
                write_json(out / "asymmetric-weighted.json", obs.as_dict())
            for i, value in obs.members.as_dict().items():
                writer.writerow([label, i, value, ref[i], errors[i], value-ref[i], upstream[i], direct_values[i]])
            comparison["seconds"] = time.monotonic() - started
            evidence[label] = comparison
            print(label, obs.definition["backend"], f'{comparison["seconds"]:.2f}s', flush=True)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-path", action="append", required=True, type=Path)
    parser.add_argument("--t1-study", type=Path)
    parser.add_argument("--phase", choices=("t1", "native", "all"), default="all")
    parser.add_argument("--full-t1-scan", action="store_true",
                        help="Also rerun the entire historical scan grid in addition to the named nodes")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.phase in ("t1", "all") and args.t1_study is None:
        parser.error("the T1 comparison requires --t1-study")
    lhapdf.setPaths([str(path.resolve()) for path in args.pdf_path] + lhapdf.paths())
    lhapdf.setVerbosity(0)
    args.output.mkdir(parents=True)
    report = {
        "versions": {"python": platform.python_version(), "lhapdf": lhapdf.version(),
                     "validphys": validphys.__version__, "numpy": np.__version__, "scipy": scipy.__version__},
        "tolerances": TOLERANCES, "quadrature": QUADRATURE, "x1_quadrature": REFERENCE_EPS,
        "denominator_rtol": DENOMINATOR_RTOL, "extreme_abs_ratio": EXTREME_ABS,
    }
    write_json(args.output / "preflight.json", report)
    started = time.monotonic()
    if args.phase in ("t1", "all"):
        report["t1"] = t1(args.output, args.t1_study, args.full_t1_scan)
    if args.phase in ("native", "all"):
        report["native_and_x1"] = native_and_x1(args.output)
    report.update(status="passed", seconds=time.monotonic() - started,
                  max_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write_json(args.output / "validation.json", report)


if __name__ == "__main__":
    main()
