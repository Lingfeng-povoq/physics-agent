"""Verify source identity, running alpha_s and the native composite uncertainty."""

import argparse
import csv
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import lhapdf
import numpy as np
from numpy.polynomial.legendre import leggauss
from ruamel.yaml import YAML
from validphys.core import PDF

import physics_agent
from physics_agent.state.records import sha256
from physics_agent.tools.lhapdf_derived import LHAPDFEnsemble
from physics_agent.tools.lhapdf_members import native_value
from physics_agent.tools.pdf_alpha_s import ReplicaAlphaSBundle
from physics_agent.tools.pdf_luminosity import Luminosity, integrate_luminosity
from physics_agent.tools.pdf_moments import grid_x_knots


def identify_members(bundle, card, spec, root):
    """Tie the canonical bundle member axis to original release files."""
    nominal = card["pdf"]
    lo, hi = card["pdfs"]
    provenance, mapped_members = [], []
    source_names = [nominal] * (len(bundle.replica_ids)+1) + [lo, hi]
    for record, path, name in zip(bundle.member_records, bundle.member_paths, source_names, strict=True):
        i = record["id"]
        source_id = i if i not in bundle.alpha_s_ids else 0
        source_path = root / name / f"{name}_{source_id:04d}.dat"
        selected = lhapdf.findFile(f"{name}/{name}_{source_id:04d}.dat")
        assert selected and Path(selected).resolve() == source_path.resolve(strict=True)
        source_bytes, bundled_bytes = source_path.read_bytes(), path.read_bytes()
        if i not in bundle.alpha_s_ids:
            assert bundled_bytes == source_bytes
        else:
            source_head, sep, source_body = source_bytes.partition(b"---")
            bundled_head, bundled_sep, bundled_body = bundled_bytes.partition(b"---")
            assert sep == bundled_sep == b"---" and source_body == bundled_body
            remaining = [line for line in bundled_head.splitlines()
                         if not line.startswith((b"AlphaS_MZ:", b"AlphaS_Vals:"))]
            assert remaining == source_head.splitlines()
        src = lhapdf.mkPDF(name, source_id)
        assert native_value(src, "memberID") == source_id
        alpha_meta = float(src.info().get_entry("AlphaS_MZ"))
        assert alpha_meta == record["alpha_s_MZ_metadata"]
        mapped_members.append(src)
        provenance.append({**record, "source_set": name, "source_member": source_id,
                           "source_file": {"path": str(source_path.resolve()), "sha256": sha256(source_path),
                                           "bytes": len(source_bytes)},
                           "match": ("entire_file" if i not in bundle.alpha_s_ids
                                     else "data_body_and_non_alpha_header")})
    assert provenance[0]["alpha_s_MZ_metadata"] == spec["nominal_alpha_s_MZ"]
    assert [r["alpha_s_MZ_metadata"] for r in provenance[-2:]] == spec["variation_alpha_s_MZ"]
    return provenance, mapped_members


def alpha_s_arrays(bundle, sources, spec):
    # Dense scale sampling also tests the table knots, near-flavour thresholds
    # and the configured observable scales.
    yaml = YAML(typ="safe")
    info = yaml.load(Path(bundle.info_file["path"]))
    knots = np.asarray(info["AlphaS_Qs"])
    mids = np.sqrt(knots[:-1]*knots[1:])
    q = np.unique(np.r_[knots, mids, spec["alpha_s_check_Q_GeV"]])
    reference = np.array([[pdf.alphasQ(value) for value in q] for pdf in sources])
    observed = np.array([[pdf.alphasQ(value) for value in q] for pdf in bundle.members])
    np.testing.assert_allclose(observed, reference, rtol=0, atol=spec["alpha_s_atol"])
    assert np.all(observed[-2] < observed[0]) and np.all(observed[-1] > observed[0])
    return q, observed, reference


def points(members, spec):
    def one(pdf, point):
        x, q = point["x"], point["Q_GeV"]
        assert native_value(pdf, "xMin") <= x <= native_value(pdf, "xMax")
        assert native_value(pdf, "q2Min") <= q*q <= native_value(pdf, "q2Max")
        return math.fsum(c*pdf.xfxQ(int(pid), x, q) for pid, c in point["coefficients"].items())

    return np.array([[one(pdf, point) for pdf in members] for point in spec["points"]])


def lumi_setup(spec, mass):
    config = spec["luminosity"]
    assert config["Q_prescription"] == "M" and config["normalization"] == "dL_dM2"
    assert config["pairs"] == [[21, 21, 1]]
    cutoff = config["absolute_y_max"]
    return Luminosity(config["sqrts_GeV"], mass, config["pairs"], y_min=-cutoff, y_max=cutoff)


def lumi_grid(bundle, sources, records, spec):
    masses = spec["luminosity"]["masses_GeV"]
    observed, original, original_gauss, independent_coarse, independent_fine = [], [], [], [], []
    source_paths = [Path(r["source_file"]["path"]) for r in records]
    # Fixed Gauss-Legendre nodes independently integrate in log(x1), giving
    # dL/dM² = integral [(x1*g1)*(x2*g2)] dlog(x1)/M².
    orders = (128, 256)
    quadratures = [leggauss(n) for n in orders]
    for mass in masses:
        lumi = lumi_setup(spec, mass)
        y0,y1 = lumi.rapidity_bounds
        centre = (y0+y1)/2 + math.log(mass/lumi.sqrts_GeV)
        length = (y1-y0)/2
        tau = (mass/lumi.sqrts_GeV)**2

        def reference(pdf, rule):
            nodes, weights = rule
            x1 = np.exp(centre+length*nodes)
            return length/mass**2 * np.dot(weights, [
                pdf.xfxQ(21, x, mass)*pdf.xfxQ(21, tau/x, mass) for x in x1
            ])

        def integrate(pdf, path):
            endpoint = [x for y in lumi.rapidity_bounds for x in lumi.fractions(y)]
            assert native_value(pdf, "xMin") <= min(endpoint) <= max(endpoint) <= native_value(pdf, "xMax")
            assert native_value(pdf, "q2Min") <= mass*mass <= native_value(pdf, "q2Max")
            return integrate_luminosity(lumi, pdf.xfxQ, x_knots=grid_x_knots(path),
                                        epsrel=1e-8, epsabs=1e-11)["dL_dM2_GeV_minus2"]

        observed.append([integrate(p, path) for p,path in zip(bundle.members,bundle.member_paths,strict=True)])
        original.append([integrate(p, path) for p, path in zip(sources, source_paths, strict=True)])
        original_gauss.append([reference(p, quadratures[1]) for p in sources])
        independent_coarse.append([reference(p, quadratures[0]) for p in bundle.members])
        independent_fine.append([reference(p, quadratures[1]) for p in bundle.members])
    observed, original, original_gauss, independent_coarse, independent_fine = (
        np.asarray(x) for x in (observed, original, original_gauss, independent_coarse, independent_fine)
    )
    tol = dict(rtol=spec["luminosity_rtol"], atol=spec["luminosity_atol_GeV_minus2"])
    np.testing.assert_allclose(independent_fine, independent_coarse, **tol)
    np.testing.assert_allclose(observed, independent_fine, **tol)
    # A source/bundle identity check uses the same solver on both sides.
    parity = dict(rtol=spec["point_rtol"], atol=spec["luminosity_atol_GeV_minus2"])
    np.testing.assert_allclose(observed, original, **parity)
    np.testing.assert_allclose(independent_fine, original_gauss, **parity)
    return {
        "luminosity_bundle": observed,
        "luminosity_sources": original,
        "luminosity_sources_gauss_256": original_gauss,
        "luminosity_gauss_128": independent_coarse,
        "luminosity_gauss_256": independent_fine,
    }


def independent_statistics(values, baseline_count):
    """Apply the two-part prescription directly to the baseline-size boundary."""
    v = np.asarray(values)
    replicas = v[1:baseline_count]
    assert len(v[baseline_count:]) == 2
    mean = replicas.mean()
    sigma = np.std(replicas, ddof=1)
    alpha_min = min(mean, *v[baseline_count:])
    alpha_max = max(mean, *v[baseline_count:])
    a_minus, a_plus = mean-alpha_min, alpha_max-mean
    t_minus, t_plus = np.hypot(sigma, a_minus), np.hypot(sigma, a_plus)
    return {"member0": v[0], "central": mean, "pdf_minus": sigma, "pdf_plus": sigma,
            "pdf_symmetric": sigma, "alpha_s_minus": a_minus, "alpha_s_plus": a_plus,
            "alpha_s_symmetric": (a_minus+a_plus)/2, "total_minus": t_minus, "total_plus": t_plus,
            "total_symmetric": (t_minus+t_plus)/2}


def compare_stats(bundle, values, original, labels, units, baseline, spec):
    tol = dict(rtol=spec["native_stats_rtol"], atol=spec["native_stats_atol_in_observable_units"])
    pdfset = lhapdf.getPDFSet(baseline)
    n_base = native_value(pdfset, "size")
    expected_keys = None
    checks, rows = [], []
    for obs, source, label, unit in zip(values, original, labels, units, strict=True):
        native = bundle.summary(dict(enumerate(obs)))
        independent = independent_statistics(obs, n_base)
        pdf_only = pdfset.uncertainty(source[:n_base].tolist(), -1, False)
        keys = tuple(independent)
        expected_keys = keys
        np.testing.assert_allclose([native[k] for k in keys], list(independent.values()), **tol)
        np.testing.assert_allclose([native["central"], native["pdf_minus"], native["pdf_plus"]],
                                   [pdf_only.central, pdf_only.errminus_pdf, pdf_only.errplus_pdf], **tol)
        checks.append(independent)
        rows.append({"observable": label, "unit": unit, **native})
    return rows, checks, expected_keys


def negative_paths(bundle, baseline):
    # A real bundle must be rejected by both ordinary-statistic entry points.
    for ordinary, category in ((lambda: LHAPDFEnsemble(bundle.name), ValueError),
                               (lambda: PDF(bundle.name).stats_class, NotImplementedError)):
        try:
            ordinary()
        except category as exc:
            assert "error" in str(exc).lower(), exc
        else:
            raise AssertionError("Ordinary PDF statistics accepted the compound bundle")

    # Native alpha_s envelopes may be one-sided. Exercise that branch using
    # the validated physical bundle axis and a transparent test observable.
    v = {i: 10.0 for i in bundle.member_ids}
    v[bundle.alpha_s_ids[0]], v[bundle.alpha_s_ids[1]] = 11, 12
    s = bundle.summary(v)
    assert s["pdf_symmetric"] == s["alpha_s_minus"] == 0 and s["total_plus"] == 2
    del v[bundle.replica_ids[0]]
    try:
        bundle.summary(v)
    except ValueError:
        pass
    else:
        raise AssertionError("Compound summary accepted an incomplete member axis")

    # Use actual LHAPDF loading of metadata-only sets to verify dispatch
    # rejects unsupported representations before loading any numerical grid.
    old_env = os.environ.get("LHAPDF_DATA_PATH")
    old_paths = lhapdf.paths()
    with TemporaryDirectory(prefix="pdf-alpha-s-reject.") as temp:
        temp = Path(temp)
        path = temp/"PA42b_validation_unsupported"
        path.mkdir()
        (path/f"{path.name}.info").write_text("NumMembers: 103\nDataVersion: 1\nErrorType: replicas+as+other\n")
        os.environ["LHAPDF_DATA_PATH"] = ":".join([str(temp), *old_paths]) + "::"
        try:
            for name in (baseline, path.name):
                try:
                    ReplicaAlphaSBundle(name)
                except ValueError as exc:
                    assert "Only replicas+as" in str(exc), exc
                else:
                    raise AssertionError("Compound route accepted an unsupported ErrorType")
        finally:
            if old_env is None:
                os.environ.pop("LHAPDF_DATA_PATH")
            else:
                os.environ["LHAPDF_DATA_PATH"] = old_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("card", type=Path)
    parser.add_argument("--bundle-root", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--spec", type=Path, default=Path(__file__).with_name("validation.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert Path(physics_agent.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[2]/"src")
    card = YAML(typ="safe").load(args.card)
    spec = json.loads(args.spec.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    lhapdf.setVerbosity(0)
    bundle = ReplicaAlphaSBundle(card["target_name"])
    assert Path(bundle.info_file["path"]).parent == (args.bundle_root / bundle.name).resolve()
    records,sources = identify_members(bundle, card, spec, args.source_root)
    q, alpha_obs, alpha_ref = alpha_s_arrays(bundle, sources, spec)
    (args.output/"members.json").write_text(json.dumps({
        "bundle": bundle.name, "type": "replicas+as", "bundle_info": bundle.info_file,
        "alpha_s_Q_GeV": q.tolist(), "baseline_replica_ids": bundle.replica_ids,
        "variation_ids": bundle.alpha_s_ids, "members": records,
    }, indent=2)+"\n")
    native_points, ref_points = points(bundle.members, spec), points(sources, spec)
    np.testing.assert_allclose(native_points, ref_points, rtol=spec["point_rtol"], atol=spec["point_atol"])
    lumi = lumi_grid(bundle, sources, records, spec)
    labels = [p["label"] for p in spec["points"]] + [f"gg-{m}-GeV" for m in spec["luminosity"]["masses_GeV"]]
    units = ["dimensionless"]*len(native_points) + ["GeV^-2"]*len(lumi["luminosity_bundle"])
    observed = np.vstack((native_points,lumi["luminosity_bundle"]))
    reference = np.vstack((ref_points,lumi["luminosity_sources"]))
    rows, independent, keys = compare_stats(bundle, observed, reference, labels, units, card["pdf"], spec)
    negative_paths(bundle, card["pdf"])
    with (args.output/"uncertainties.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(args.output/"arrays.npz", member_ids=bundle.member_ids, alpha_s_Q_GeV=q,
                        alpha_s_bundle=alpha_obs, alpha_s_sources=alpha_ref, points_bundle=native_points,
                        points_sources=ref_points, **lumi,
                        independent_stats_keys=keys,
                        independent_stats=np.array([[r[k] for k in keys] for r in independent]))
    lum_floor = spec["luminosity_atol_GeV_minus2"] / spec["luminosity_rtol"]
    lum_scale = np.maximum(abs(lumi["luminosity_bundle"]), lum_floor)
    maxima = {
        "max_alpha_s_absolute_delta": float(np.max(abs(alpha_obs-alpha_ref))),
        "max_point_absolute_delta": float(np.max(abs(native_points-ref_points))),
        "max_luminosity_source_absolute_delta": float(np.max(abs(
            lumi["luminosity_bundle"]-lumi["luminosity_sources"]))),
        "max_luminosity_scaled_delta": float(np.max(abs(
            lumi["luminosity_gauss_256"]-lumi["luminosity_bundle"])/lum_scale)),
        "max_luminosity_refinement_scaled_delta": float(np.max(abs(
            lumi["luminosity_gauss_256"]-lumi["luminosity_gauss_128"])/lum_scale)),
        "max_lhapdf_independent_stats_absolute_delta": float(max(
            abs(row[k]-ind[k]) for row,ind in zip(rows,independent,strict=True) for k in keys)),
    }
    report = {
        "status":"passed", "case": spec, "card": card, "counts":{"members":len(records),
        "baseline_replicas":len(bundle.replica_ids), "alpha_s_appendages":len(bundle.alpha_s_ids),
        "runtime_alpha_s_scales":len(q), "observables":len(rows)}, "maxima":maxima,
        "negative_paths":["ordinary interfaces reject the bundle", "unsupported compound type rejected",
                          "one-sided alpha_s envelope", "incomplete member axis rejected"],
        "runtime":{"python":platform.python_version(), "lhapdf":lhapdf.version(),
                   "nnpdf":version("nnpdf"), "numpy":version("numpy"), "physics_agent":physics_agent.__file__},
    }
    (args.output/"checks.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(maxima, indent=2))


if __name__ == "__main__":
    main()
