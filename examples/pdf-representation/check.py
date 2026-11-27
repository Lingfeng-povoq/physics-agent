"""Check a native PDF conversion on fixed PDF points and a linear DIS FK."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform

import lhapdf
import numpy as np
from ruamel.yaml import YAML
from scipy.stats import chi2, norm
from validphys.convolution import FK_FLAVOURS, predictions
from validphys.core import PDF
from validphys.mc2hessian import mc2hessian_xgrid
from validphys.pdfbases import ALL_FLAVOURS, evolution
from validphys.pdfgrids import xplotting_grid

import physics_agent
from physics_agent.state.records import sha256
from physics_agent.tools.lhapdf_derived import LHAPDFEnsemble
from physics_agent.tools.lhapdf_members import native_value
from physics_agent.tools.nnpdf_comparison import compare_nnpdf_dataset, prepare_nnpdf_dataset
from physics_agent.tools.pdf_derived import MemberValues, member_covariance
from physics_agent.tools.pdf_statistics import ONE_SIGMA_CL


def check_published_grid(raw, final, n_members, error_type):
    """Check every body from the native writer and record its original metadata."""
    yaml = YAML(typ="safe")
    raw_info = raw / f"{raw.name}.info"
    final_info = final / f"{final.name}.info"
    source, published = yaml.load(raw_info), yaml.load(final_info)
    assert source["NumMembers"] == published["NumMembers"] == n_members
    assert source["ErrorType"] == published["ErrorType"] == error_type
    assert "SetIndex" not in published
    if error_type == "replicas":
        assert "ErrorConfLevel" not in source and "ErrorConfLevel" not in published
    allowed = {"SetIndex", "ErrorConfLevel"}
    assert {k:v for k,v in source.items() if k not in allowed} == {
        k:v for k,v in published.items() if k not in allowed}
    records = []
    for i in range(n_members):
        raw_member = raw / f"{raw.name}_{i:04d}.dat"
        pub_member = final / f"{final.name}_{i:04d}.dat"
        raw_header, sep, raw_body = raw_member.read_bytes().partition(b"---")
        pub_header, pub_sep, pub_body = pub_member.read_bytes().partition(b"---")
        assert sep == pub_sep == b"---" and raw_body == pub_body
        local_type = ("central" if i == 0 else
                      "replica" if error_type == "replicas" else "error")
        assert f"PdfType: {local_type}".encode() in pub_header.splitlines()
        if error_type == "replicas" and i > 0:
            assert f"FromHessReplica: {i-1}".encode() in raw_header.splitlines()
        if i == 0 and error_type in {"replicas", "hessian"}:
            expected = b"PdfType: replica" if error_type == "replicas" else b"PdfType: centra"
            assert expected in raw_header.splitlines()
        else:
            assert raw_header == pub_header
        records.append({"member": i, "raw_sha256": sha256(raw_member),
                        "published_sha256": sha256(pub_member),
                        "raw_bytes": raw_member.stat().st_size,
                        "published_bytes": pub_member.stat().st_size})
    return {"raw_path": str(raw.resolve()), "published_path": str(final.resolve()),
            "raw_info_sha256": sha256(raw_info), "published_info_sha256": sha256(final_info),
            "raw_metadata": source, "published_metadata": published,
            "bodies_equal": n_members, "files": records}


def explicit_dis(ensemble, prepared):
    """Contract the selected native FK rows with directly evaluated LHAPDF values."""
    dataset = prepared.native_dataset
    fk_spec, = dataset.fkspecs
    fk = fk_spec.load_with_cuts(dataset.cuts)
    assert not fk.hadronic and not fk_spec.legacy and dataset.op == "NULL"
    indices = evolution._to_indexes(FK_FLAVOURS[fk.sigma.columns])
    transformation = evolution.from_flavour_mat[indices]
    span = np.flatnonzero(np.any(transformation != 0, axis=0))
    flavours = [ALL_FLAVOURS[i] for i in span]
    rotation = transformation[:, span]
    size = ensemble.ensemble.size
    point_ids = prepared.experimental.point_ids
    result = np.empty((size, len(point_ids)))
    settings = ensemble.provenance["member_settings"]
    assert all(m["q_min"] <= fk.Q0 <= m["q_max"] for m in settings)
    assert all(m["grid_x_min"] <= min(fk.xgrid) <= max(fk.xgrid) <= m["grid_x_max"] for m in settings)
    subgrids = []
    for point in point_ids:
        used = fk.sigma.xs(point, level=0)
        subgrids.append((used.index.to_numpy(dtype=int), used.to_numpy()))
    for i, meta in enumerate(settings):
        native = ensemble.member_evaluator(i)
        supported = set(meta["flavours"])
        vals = np.array([[native(pid, x, fk.Q0) if pid in supported else 0.0 for x in fk.xgrid]
                         for pid in flavours])
        rotated = (rotation @ vals).T
        result[i] = [np.sum(rotated[rows] * coeffs) for rows, coeffs in subgrids]
    return result, {"fk_Q_GeV": fk.Q0, "point_ids": list(point_ids), "pdf_flavours_in_rotation": flavours,
                    "fk_column_ids": fk.sigma.columns.tolist()}


def native_replica_sd(replicas):
    """Replay LHAPDF 6.5.6's raw-moment accumulation in member order."""
    total = np.zeros(replicas.shape[1])
    squares = np.zeros_like(total)
    for row in replicas:
        total += row
        squares += row*row
    n = len(replicas)
    variance = n/(n-1)*(squares/n-(total/n)**2)
    return np.sqrt(np.maximum(variance, 0))


def member_data(name, spec, prepared, comparison, fk_input, arrays, tag):
    ensemble = LHAPDFEnsemble(name, positivity="native")
    current = ensemble.provenance
    for key in ("set_sha256", "lhapdf_version", "positivity"):
        assert current[key] == fk_input[key], key
    current_members = current["member_sha256"]
    previous_members = {int(i): digest for i, digest in fk_input["member_sha256"].items()}
    assert current_members == previous_members, "FK input member hashes differ"
    point_values = np.array([
        ensemble.point({p["pid"]: 1}, p["x"], p["Q"]).members.values for p in spec["pdf_points"]
    ]).T
    fk_values, fk_axes = explicit_dis(ensemble, prepared)
    aligned = np.asarray(comparison["predictions"]).T
    if comparison["point_ids"] != fk_axes["point_ids"]:
        raise ValueError("Selected DIS point axes differ")
    if comparison["member_ids"] != list(range(ensemble.ensemble.size)):
        raise ValueError("Native member IDs differ")
    rtol = spec["fk_provider_rtol"]
    np.testing.assert_allclose(aligned, fk_values, rtol=rtol, atol=1e-14)
    values = np.column_stack((point_values, aligned))
    stats = [MemberValues(ensemble.ensemble, dict(enumerate(column))) for column in values.T]
    summaries = [obs.summary(replica_ddof=1) for obs in stats]
    cov = np.array([[member_covariance(a, b, replica_ddof=1) for b in stats] for a in stats])
    np.testing.assert_allclose(np.sqrt(np.diag(cov)), [s["error"] for s in summaries], rtol=rtol)
    lhanset = lhapdf.getPDFSet(name)
    # LHAPDF applies the native master formulas, including asymmetric Hessian errors.
    errs = [lhanset.uncertainty(column.tolist(), ONE_SIGMA_CL) for column in values.T]
    is_replica = ensemble.ensemble.error_type == "replicas"
    if is_replica:
        replay_sd = native_replica_sd(values[1:])
        np.testing.assert_allclose(np.std(values[1:], axis=0, ddof=1),
                                   [s["error"] for s in summaries], rtol=rtol, atol=1e-14)
    for attr, field in (("central", "central"), ("errsymm_pdf", "error"),
                        ("errplus_pdf", "error_plus"), ("errminus_pdf", "error_minus")):
        expected = replay_sd if is_replica and attr != "central" else [s[field] for s in summaries]
        np.testing.assert_allclose([getattr(e, attr) for e in errs], expected, rtol=rtol, atol=1e-14)
    total_sym = np.array([e.errsymm for e in errs])
    np.testing.assert_allclose(total_sym, [(e.errplus_pdf+e.errminus_pdf)/2 for e in errs],
                               rtol=rtol, atol=1e-14)
    arrays[f"{tag}_lhapdf_core_pdf_errors"] = [
        [e.errsymm_pdf, e.errplus_pdf, e.errminus_pdf] for e in errs
    ]
    arrays[f"{tag}_lhapdf_total_symmetrized"] = total_sym
    for stored, manual in zip(comparison["prediction_summaries"], summaries[len(spec["pdf_points"]):],
                              strict=True):
        for field in ("central", "error", "error_plus", "error_minus", "member0"):
            np.testing.assert_allclose(stored[field], manual[field], rtol=rtol, atol=1e-14)
    arrays[f"{tag}_values"] = values
    arrays[f"{tag}_direct_fk"] = fk_values
    arrays[f"{tag}_cov"] = cov
    arrays[f"{tag}_errors"] = np.array([[r[k] for k in ("error", "error_plus", "error_minus")]
                                       for r in summaries])
    arrays[f"{tag}_member0"] = values[0]
    arrays[f"{tag}_reported_central"] = [r["central"] for r in summaries]
    return values, cov, ensemble.ensemble, {
        "name": name, "type": ensemble.ensemble.error_type, "size": ensemble.ensemble.size,
        "native_cl": ensemble.ensemble.native_confidence_level, "fk_axes": fk_axes,
        "fk_max_abs_difference": float(np.max(abs(aligned-fk_values))),
        "lhapdf_stable_stat_max_abs_difference": max(abs(e.errsymm_pdf-s["error"])
                                                    for e,s in zip(errs,summaries,strict=True)),
    }


def verify_conversion(values, target, target_cov, expected, target_directions, scales, spec):
    """Compare independently propagated directions and native grid readback."""
    sigma = np.asarray(scales)
    if not np.all(sigma > 0):
        raise ValueError("Validation axes need nonzero source uncertainty")
    vector_error = np.max(abs(target - expected) / sigma, axis=0)
    central_error = abs(target[0] - values[0]) / sigma
    independent_cov = target_directions.T @ target_directions
    cov_error = abs(target_cov - independent_cov) / np.outer(sigma, sigma)
    if max(central_error) > spec["member0_max_abs_in_sigma"]:
        raise ValueError(f"Member 0 does not preserve the source central PDF: {central_error}")
    if max(vector_error) > spec["member_max_abs_in_sigma"]:
        raise ValueError(f"Readback differs from the expected coefficient propagation: {vector_error}")
    if np.max(cov_error) > spec["covariance_max_abs_in_product_of_sigma"]:
        raise ValueError(f"Readback covariance differs from the coefficient propagation: {np.max(cov_error)}")
    return {"max_member_difference_over_source_sigma": float(max(vector_error)),
            "max_central_difference_over_source_sigma": float(max(central_error)),
            "max_covariance_difference_over_product_of_source_sigmas": float(np.max(cov_error))}


def compression(card, spec, source, target, cov_in, cov_out, arrays):
    pdf = PDF(card["pdf"])
    grid = mc2hessian_xgrid(**{k:card[k] for k in ("xmin", "xminlin", "xmax", "nplog", "nplin") if k in card})
    basis_grid = xplotting_grid(pdf, card["Q"], xgrid=grid)
    fit = basis_grid.grid_values.data.reshape(len(pdf), -1)
    matrix = (fit[1:] - fit[0]).T
    # An independently assembled input matrix uses the same SVD conventions
    # as the native representation. Signs are removed from covariance checks.
    _, singular, vh = np.linalg.svd(matrix, full_matrices=False)
    rank = np.count_nonzero(singular > spec["rank_relative_threshold"]*singular[0])
    directions = card["Neig"]
    assert 1 <= directions <= rank
    count = len(fit) - 1
    map_to_directions = vh[:directions] / np.sqrt(count-1)
    source_displacement = source[1:] - source[0]
    output_displacement = map_to_directions @ source_displacement
    expected = np.vstack((source[0], source[0]+output_displacement))
    report = verify_conversion(source, target, cov_out, expected, output_displacement,
                               np.sqrt(np.diag(cov_in)), spec)
    full = source_displacement.T @ source_displacement / (count-1)
    projected = output_displacement.T @ output_displacement
    omitted = full-projected
    np.testing.assert_allclose(full-cov_in, count/(count-1)*np.outer(
        source[1:].mean(axis=0)-source[0], source[1:].mean(axis=0)-source[0]), rtol=1e-7, atol=1e-14)
    assert min(np.linalg.eigvalsh(omitted)) >= -1e-12*np.linalg.norm(full, ord=2)
    report.update({"rank": int(rank), "retained_directions": directions,
                   "training_grid_shape_flavour_x": [len(basis_grid.flavours), len(grid)],
                   "training_grid_flavours": [int(i) for i in basis_grid.flavours],
                   "training_fraction_retained": float(np.sum(singular[:directions]**2)/np.sum(singular**2)),
                   "variance_fraction_retained_about_member0": (np.diag(projected)/np.diag(full)).tolist(),
                   "published_error_over_mc_replica_std": np.sqrt(np.diag(cov_out)/np.diag(cov_in)).tolist()})
    arrays.update(training_x=grid, training_X=matrix, training_singular=singular,
                  training_right_vectors=vh, expected_output=expected,
                  projected_cov=projected, full_cov_about_member0=full, omitted_cov=omitted)
    return report


def sampling_limits(deltas, sampled, expected_sampled, centre, alpha, arrays):
    """Use normal means and chi-square variances in fixed linear projections."""
    p = deltas.shape[1]
    sigma = np.linalg.norm(deltas, axis=0)
    identity = np.diag(1 / sigma)
    projections, labels = list(identity), [f"axis:{i}" for i in range(p)]
    for i in range(p):
        for j in range(i+1, p):
            for sign in (-1, 1):
                projections.append(identity[i]+sign*identity[j])
                labels.append(f"axis:{i}{'+' if sign == 1 else '-'}axis:{j}")
    projections = np.asarray(projections)
    variances = np.sum((deltas @ projections.T)**2, axis=0)
    if np.any(variances <= 0):
        raise ValueError("A fixed sampling projection has zero theoretical variance")
    n = len(sampled)
    def statistics(sample):
        projected = (sample-centre) @ projections.T
        ratios = np.var(projected, ddof=1, axis=0) / variances
        z = np.abs(np.mean(projected, axis=0)*np.sqrt(n/variances))
        return ratios, z

    ratios, z = statistics(sampled)
    replay_ratios, replay_z = statistics(expected_sampled)
    # Bonferroni for both mean/variance and both tails.
    tail = alpha / (4*len(labels))
    z_limit = norm.isf(tail)
    interval = [chi2.ppf(tail, n-1)/(n-1), chi2.isf(tail, n-1)/(n-1)]
    failed_mean = z > z_limit
    failed_variance = (ratios < interval[0]) | (ratios > interval[1])
    # The exact fixed-seed model distinguishes a surprising draw from an
    # implementation error. Keep every threshold and every failed projection.
    np.testing.assert_array_equal(failed_mean, replay_z > z_limit)
    np.testing.assert_array_equal(failed_variance, (replay_ratios < interval[0]) | (replay_ratios > interval[1]))
    arrays.update(sampling_projections=projections, sampling_population_variances=variances,
                  sampling_variance_ratios=ratios, sampling_mean_z=z,
                  sampling_replay_variance_ratios=replay_ratios, sampling_replay_mean_z=replay_z)
    failed = failed_mean | failed_variance
    return {"passed": bool(not np.any(failed)), "projection_labels": labels, "familywise_alpha": alpha,
            "mean_z_limit": z_limit, "max_mean_z": max(z), "max_replay_mean_z": max(replay_z),
            "variance_ratio_interval": interval, "min_variance_ratio": min(ratios),
            "max_variance_ratio": max(ratios),
            "failed_projections": [
                 {"label": labels[i], "mean_failed": bool(failed_mean[i]),
                  "variance_failed": bool(failed_variance[i]), "mean_z": z[i],
                  "replay_mean_z": replay_z[i], "variance_ratio": ratios[i],
                  "replay_variance_ratio": replay_ratios[i]} for i in np.flatnonzero(failed)
            ]}


def from_hessian(card, spec, values, target, cov_in, cov_out, ensemble, arrays):
    source_type = ensemble.error_type
    scale = norm.isf((1-ONE_SIGMA_CL/100)/2) / norm.isf((1-ensemble.native_confidence_level/100)/2)
    if source_type == "hessian":
        # This sign reproduces the installed native ordering. Symmetric covariance
        # is invariant to each direction's sign, but the seed replay is not.
        deltas = (values[2::2] - values[1::2])*scale/2
        up = np.maximum(np.maximum(values[1::2]-values[0], values[2::2]-values[0]), 0)
        down = np.maximum(np.maximum(values[0]-values[1::2], values[0]-values[2::2]), 0)
        np.testing.assert_allclose(np.linalg.norm(up, axis=0)*scale, arrays["source_errors"][:, 1], rtol=2e-12)
        np.testing.assert_allclose(np.linalg.norm(down, axis=0)*scale, arrays["source_errors"][:, 2], rtol=2e-12)
    else:
        deltas = (values[1:] - values[0])*scale
    np.testing.assert_allclose(deltas.T @ deltas, cov_in, rtol=spec["paired_statistics_rtol"], atol=1e-15)
    draws = np.random.RandomState(card["watt_thorne_rnd_seed"]).standard_normal(
        size=(card["num_members"], len(deltas)))
    expected = np.vstack((values[0], values[0]+draws@deltas))
    expected_resid = expected[1:]-expected[1:].mean(axis=0)
    report = verify_conversion(values, target, cov_out, expected, expected_resid/np.sqrt(len(draws)-1),
                               np.sqrt(np.diag(cov_in)), spec)
    report.update({"input_directions": len(deltas), "mc_replicas": len(draws),
                   "seed_MT19937": card["watt_thorne_rnd_seed"], "cl_scale_to_one_sigma": scale,
                   "published_error_over_parent_hessian_symmetric_error":
                       np.sqrt(np.diag(cov_out)/np.diag(cov_in)).tolist(),
                   "sampling": sampling_limits(deltas, target[1:], expected[1:], values[0],
                                               spec["sampling_familywise_alpha"], arrays)})
    arrays.update(hessian_unit_deltas=deltas, random_coefficients=draws, expected_output=expected)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("card", type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--published", required=True, type=Path)
    parser.add_argument("--source-alias", type=Path, help="Validated metadata-only source alias")
    parser.add_argument("--reuse-fk", type=Path, help="Saved FK output to recheck against direct grid contraction")
    parser.add_argument("--spec", type=Path, default=Path(__file__).with_name("validation.json"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    card = YAML(typ="safe").load(args.card)
    spec = json.loads(args.spec.read_text())
    source = args.source_alias.name if args.source_alias else card["pdf"]
    target = args.published.name
    locations = [(target, args.published)]
    if args.source_alias:
        locations.append((source, args.source_alias))
    for name, folder in locations:
        path = lhapdf.findFile(f"{name}/{name}.info")
        if not path or Path(path).resolve().parent != folder.resolve():
            parser.error(f"The requested grid is not LHAPDF's active copy: {folder}")
    assert Path(physics_agent.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[2]/"src")
    args.output.mkdir(parents=True, exist_ok=False)
    lhapdf.setVerbosity(0)
    prepared = prepare_nnpdf_dataset(**spec["fk"], profile=args.profile)
    if args.source_alias:
        original = Path(lhapdf.findFile(f"{card['pdf']}/{card['pdf']}.info")).parent
        n_members = native_value(lhapdf.getPDFSet(source), "size")
        alias = check_published_grid(original, args.source_alias, n_members, "hessian")
        (args.output/"source-alias-grid.json").write_text(json.dumps(alias, indent=2)+"\n")
    if args.reuse_fk:
        compared = json.loads(args.reuse_fk.read_text())
        assert compared["dataset"]["identity"] == prepared.provenance["identity"]
        assert compared["dataset"]["fk_tables"] == prepared.provenance["fk_tables"]
        assert set(compared["comparisons"]) == {source, target}
    else:
        compared = compare_nnpdf_dataset(prepared, [source, target], replica_ddof=1)
        # Release the native member objects before independent LHAPDF readback.
        predictions.cache_clear()
        PDF.load.cache_clear()
    arrays = {"experimental_covariance": prepared.experimental.covariance,
              "experimental_values": prepared.experimental.values}
    (args.output/"fk-comparison.json").write_text(json.dumps(compared, indent=2, allow_nan=False)+"\n")
    initial, cis, source_ensemble, sr = member_data(source, spec, prepared, compared["comparisons"][source],
                                                    compared["pdf_inputs"][source], arrays, "source")
    converted, cos, target_ensemble, tr = member_data(target, spec, prepared, compared["comparisons"][target],
                                                      compared["pdf_inputs"][target], arrays, "target")
    record = check_published_grid(args.raw, args.published, target_ensemble.size, target_ensemble.error_type)
    (args.output/"native-and-published-grids.json").write_text(json.dumps(record, indent=2)+"\n")
    if source_ensemble.error_type == "replicas":
        assert target_ensemble.error_type == "symmhessian" and target_ensemble.size == card["Neig"] + 1
        result = compression(card, spec, initial, converted, cis, cos, arrays)
    else:
        assert target_ensemble.error_type == "replicas" and target_ensemble.size == card["num_members"] + 1
        result = from_hessian(card, spec, initial, converted, cis, cos, source_ensemble, arrays)
    sampling_ok = result.get("sampling", {}).get("passed", True)
    status = "passed" if sampling_ok else "verified_conversion_with_sampling_gate_failure"
    result.update({"status":status, "source": sr, "target": tr, "config": card, "validation": spec,
                   "runtime": {"python": platform.python_version(), "lhapdf": lhapdf.version(),
                               "packages": {p: version(p) for p in ("nnpdf","numpy","scipy","reportengine","pineappl")},
                               "physics_agent": physics_agent.__file__, "lhapdf_paths": lhapdf.paths()}})
    np.savez_compressed(args.output/"arrays.npz", **arrays)
    (args.output/"checks.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(f"{source} → {target}: {status}", flush=True)


if __name__ == "__main__":
    main()
