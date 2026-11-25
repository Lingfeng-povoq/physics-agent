"""Validate the released Hessian convolution and a preregistered linear update."""

import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import resource
import time

import lhapdf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter
import numpy as np
import scipy
from scipy.optimize import least_squares
from scipy.special import ndtri
import validphys
from validphys.convolution import _gv_hadron_predictions, predictions
from validphys.pdfbases import evolution

from physics_agent.state.records import sha256 as file_sha256
from physics_agent.tools.dataset_comparison import ExperimentalData, MemberPredictions
from physics_agent.tools.lhapdf_derived import LHAPDFEnsemble
from physics_agent.tools.nnpdf import dataset_arguments, local_api
from physics_agent.tools.nnpdf_comparison import compare_nnpdf_dataset, prepare_nnpdf_dataset
from physics_agent.tools.pdf_derived import Ensemble
from physics_agent.tools.pdf_luminosity import Luminosity, integrate_luminosity, symmetric_pair
from physics_agent.tools.pdf_moments import Moment, grid_x_knots
from physics_agent.tools.pdf_profiling import HessianBasis, profile_dataset
from physics_agent.tools.pdf_statistics import ONE_SIGMA_CL


def dump(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def csv_rows(path, header, values):
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(values)


def check(actual, expected, tolerance):
    a, b = np.asarray(actual), np.asarray(expected)
    assert a.shape == b.shape
    np.testing.assert_allclose(a, b, **tolerance, equal_nan=False)
    return float(np.max(abs(a - b)))


def native_checks(config, prepared, result, basis):
    item, name, tol = config["dataset"], config["prior_pdf"], config["tolerances"]
    api = local_api()
    args = dataset_arguments({
        "pdfs": [name], "dataset_input": {"dataset": item["name"], "variant": item["variant"], "cfac": item["cfactors"]},
        "theoryid": item["theoryid"], "use_cuts": item["cuts"], "use_t0": False,
    }) | {"use_pdferr": False}
    spec = api.dataset(**args)
    native_pdf = api.pdf(pdf=name)
    actual_members = native_pdf.load().members
    ids, member_ids = result["point_ids"], result["member_ids"]
    assert list(spec.cuts.load()) == ids == item["point_ids"]
    assert [i + 1 for i in ids] == list(spec.load_commondata().central_values.index)
    assert [int(p.memberID) for p in actual_members] == member_ids == list(range(101))
    frame = predictions(spec, native_pdf)
    assert list(frame.index) == ids and list(frame.columns) == member_ids
    d, t = api.results(**args)
    values = np.asarray(result["predictions"])
    native_set = lhapdf.getPDFSet(name)
    cl = basis.ensemble.native_confidence_level
    assert native_set.errorType == native_pdf.error_type == "symmhessian"
    assert native_set.errorConfLevel == cl and native_set.dataversion == config["data_version"]
    assert [str(p.type) for p in actual_members] == ["central"] + ["error"] * 100
    # NNPDF3.1's info omits ErrorConfLevel. Each binding's resolved default
    # must be applied to the same published member deviations.
    raw_validphys = native_pdf.stats_class(frame.to_numpy().T).std_error()
    validphys_cl = float(native_pdf.error_conf_level)
    validphys_scale = ndtri((1 + validphys_cl / 100) / 2) / ndtri((1 + cl / 100) / 2)
    corrected = raw_validphys * validphys_scale
    lh = np.array([native_set.uncertainty(row.tolist(), ONE_SIGMA_CL).errsymm for row in values])
    member = MemberPredictions(prepared.experimental.identity, basis.ensemble, ids, member_ids, values)
    sigma = np.linalg.norm(basis.response(member).linear, axis=1)
    checks = {
        "prediction_to_native_max_abs": check(values, frame, tol["prediction"]),
        "prediction_to_native_results_max_abs": check(values, t.rawdata, tol["prediction"]),
        "data_to_native_max_abs": check(result["data"], d.central_value, tol["prediction"]),
        "experimental_covariance_to_native_max_abs": check(result["covariance"], d.covmat, tol["prediction"]),
        "prior_sigma_to_lhapdf_max_abs": check(sigma, lh, tol["native_uncertainty"]),
        "prior_sigma_to_harmonized_validphys_max_abs": check(sigma, corrected, tol["native_uncertainty"]),
        "raw_validphys_vs_lhapdf_sigma_max_rel": float(max(abs(raw_validphys / lh - 1))),
        "lhapdf_native_cl": cl, "validphys_raw_cl": validphys_cl,
        "validphys_rescale_to_chosen_coordinates": float(validphys_scale),
        "commondata_entries": [i + 1 for i in ids], "point_ids": ids, "member_ids": member_ids,
    }
    return native_pdf, native_set, member, checks, frame.to_numpy(), lh, raw_validphys, corrected


def synthetic_problem(config, prepared, member, basis):
    settings = config["synthetic"]
    response = basis.response(member)
    base_cov = prepared.experimental.covariance
    covariance = base_cov * settings["covariance_multiplier"]
    lower = np.linalg.cholesky(covariance)
    j = response.linear
    white = np.linalg.solve(lower, j)
    _, singular, vh = np.linalg.svd(white, full_matrices=True)
    lead = vh[0].copy()
    pivot = int(np.argmax(np.abs(lead)))
    lead *= np.sign(lead[pivot])
    truth = settings["truth_norm"] * lead
    assert settings["bit_generator"] == "PCG64"
    noise = np.random.Generator(np.random.PCG64(settings["seed"])).standard_normal(white.shape[0])
    synthetic_data = response.center + j @ truth + lower @ noise
    record = {
        "scope": config["scope"], "settings": settings, "registered_identity": prepared.experimental.identity,
        "point_ids": member.point_ids, "member_ids": member.member_ids,
        "truth": truth.tolist(), "truth_orientation_pointing_member_direction": pivot + 1,
        "noise_standard_normals": noise.tolist(), "whitened_response_singular_values": singular.tolist(),
        "prior_prediction": response.center.tolist(), "synthetic_data": synthetic_data.tolist(),
    }
    identifier = "synthetic:sha256:" + sha256(
        json.dumps(record, sort_keys=True).encode() + covariance.astype("<f8").tobytes()
    ).hexdigest()
    record["identity"] = identifier
    exp = ExperimentalData(identifier, member.point_ids, synthetic_data, member.point_ids, covariance,
                           settings["covariance"])
    predictions_ = MemberPredictions(identifier, basis.ensemble, member.point_ids, member.member_ids, member.values)
    rank = np.linalg.matrix_rank(white)
    return record, exp, predictions_, lead, vh[rank:].T, rank


def check_solve(config, fit, truth_record, lead, null_directions, rank):
    tolerances = config["tolerances"]
    c, j, y0, y, p = (fit.experimental_covariance, fit.response_matrix, fit.prior_prediction,
                       fit.data, fit.prior_penalty)
    # Independent calculation with an explicit Gaussian posterior precision.
    p_post = p + j.T @ np.linalg.solve(c, j)
    expected_cov = np.linalg.inv(p_post)
    expected_shift = expected_cov @ (j.T @ np.linalg.solve(c, y - y0))
    res = y - (y0 + j @ expected_shift)
    prior_res = y - y0
    solved_chi, solved_pen = res @ np.linalg.solve(c, res), expected_shift @ p @ expected_shift
    chol_c, chol_p = np.linalg.cholesky(c), np.linalg.cholesky(p)

    def residual(z):
        return np.r_[np.linalg.solve(chol_c, y-y0-j@z), chol_p.T @ z]

    jac = np.vstack((-np.linalg.solve(chol_c, j), chol_p.T))
    optimum = least_squares(residual, np.zeros(j.shape[1]), jac=lambda _: jac, gtol=1e-14)
    assert optimum.success
    lead_reduction = float(1 - lead @ fit.posterior_parameter_covariance @ lead)
    shift_norm = float(np.linalg.norm(fit.parameter_shift))
    assert lead_reduction >= config["diagnostics"]["minimum_leading_mode_variance_reduction"]
    assert shift_norm >= config["diagnostics"]["minimum_shift_norm"]
    assert fit.objective <= fit.prior_data_chi2
    check_log = {
        "independent_shift_max_abs": check(fit.parameter_shift, expected_shift, tolerances["solve"]),
        "independent_covariance_max_abs": check(fit.posterior_parameter_covariance, expected_cov, tolerances["solve"]),
        "independent_objective_components_max_abs": check(
            [fit.prior_data_chi2, fit.posterior_data_chi2, fit.penalty_chi2, fit.objective],
            [prior_res @ np.linalg.solve(c, prior_res), solved_chi, solved_pen, solved_chi + solved_pen],
            tolerances["solve"]),
        "independent_optimizer_shift_max_abs": check(optimum.x, fit.parameter_shift, tolerances["independent_optimizer"]),
        "independent_optimizer_objective_max_abs": check(2*optimum.cost, fit.objective, tolerances["solve"]),
        "unobserved_covariance_to_identity_max_abs": check(
            null_directions.T @ fit.posterior_parameter_covariance @ null_directions,
            np.eye(null_directions.shape[1]), tolerances["solve"]),
        "measured_rank": int(rank), "unobserved_count": null_directions.shape[1],
        "lead_prior_to_posterior_variance_reduction": lead_reduction,
        "shift_norm": shift_norm, "leading_mode_truth": float(lead @ np.array(truth_record["truth"])),
        "leading_mode_posterior": float(lead @ fit.parameter_shift),
        "leading_mode_posterior_sigma": float(np.sqrt(lead @ fit.posterior_parameter_covariance @ lead)),
        "native_extrapolation_diagnostic_directions": fit.diagnostics["native_steps_exceeded"],
    }
    return check_log, expected_shift, expected_cov, optimum.x


def reconvolve_data_diagnostic(config, prepared, native_pdf, prior_members, fit, truth):
    # Reuse validphys's hadronic contraction with a linearly reconstructed
    # PDF at each input node. This check is specific to this registered FK
    # fixture and leaves the production objective and predictions untouched.
    spec = prepared.native_dataset
    assert spec.op == "NULL" and len(spec.fkspecs) == 1
    table = spec.fkspecs[0].load_with_cuts(spec.cuts)
    assert table.hadronic and all(pdf == native_pdf for pdf in table.determine_pdfs(native_pdf))

    def evaluate(shift):
        steps = shift / np.asarray(fit.basis.native_steps)
        weights = np.r_[1 - steps.sum(), steps]

        def grid(**query):
            member_grid = evolution.grid_values(native_pdf, **query)
            return np.tensordot(weights, member_grid, axes=1)[None, ...]

        frame = _gv_hadron_predictions(table, grid)
        assert list(frame.index) == list(prior_members.point_ids) and list(frame.columns) == [0]
        return frame.to_numpy()[:, 0]

    baseline = evaluate(np.zeros_like(truth))
    prior_difference = check(baseline, fit.prior_prediction, config["tolerances"]["prediction"])
    result = {"method": "native hadronic reconvolution of linearly shifted PDF values",
              "baseline_max_abs": prior_difference}
    c = fit.experimental_covariance
    for label, shift in (("injected_truth", truth), ("profiled", fit.parameter_shift)):
        reconvolved = evaluate(shift)
        linear = fit.prior_prediction + fit.response_matrix @ shift
        difference = reconvolved - linear
        signal = linear - fit.prior_prediction
        delta_norm = float(np.sqrt(difference @ np.linalg.solve(c, difference)))
        signal_norm = float(np.sqrt(signal @ np.linalg.solve(c, signal)))
        result[label] = {
            "reconvolved_prediction": reconvolved.tolist(), "linear_prediction": linear.tolist(),
            "difference": difference.tolist(), "difference_max_abs": float(np.max(abs(difference))),
            "covariance_whitened_difference_norm": delta_norm,
            "covariance_whitened_linear_shift_norm": signal_norm,
            "even_to_linear_scale": delta_norm / signal_norm,
        }
    return result


def derived_observables(config, fit, native_pdf, native_set, provenance, out):
    o, tol = config["observables"], config["tolerances"]
    pdf = LHAPDFEnsemble(config["prior_pdf"], positivity=config["positivity"], data_version=config["data_version"])
    assert pdf.ensemble == fit.basis.ensemble
    assert pdf.provenance["member_sha256"] == provenance["member_sha256"]
    strange = {3: 1, -3: 1}
    light = {-1: 1, -2: 1}
    point = pdf.point_ratio(strange, light, x=o["x"], Q_GeV=o["Q_GeV"], denominator_rtol=1e-8)
    assert point.ratio.complete and not point.ratio.near_zero_denominator_members
    moment = pdf.moment(Moment({21: 1}, o["moment_order"], o["Q_GeV"], *o["moment_range"]))
    definition = Luminosity(o["gg_sqrts_GeV"], o["gg_mass_GeV"], symmetric_pair(21, 21))
    luminosity = pdf.luminosity(definition)
    assert not luminosity.definition["x_outside_grid_members"]
    values = {
        "strange sea xf": point.numerator.members, "strange sea ratio": point.ratio.as_observable(),
        "finite gluon moment": moment.members, "gg luminosity": luminosity.members,
    }
    result = fit.propagate(values)
    obs_matrix = np.array([v.values for v in values.values()])
    row_native = [native_set.uncertainty(row.tolist(), ONE_SIGMA_CL).errsymm for row in obs_matrix]
    error_difference = check(result["prior_sigma"], row_native, tol["native_uncertainty"])
    j = (obs_matrix[:, 1:] - obs_matrix[:, :1]) / np.asarray(fit.basis.native_steps)
    expected = obs_matrix[:, 0] + j @ fit.parameter_shift
    expected_cov = j @ fit.posterior_parameter_covariance @ j.T
    independent = {"center_abs": check(result["posterior_center"], expected, tol["solve"]),
                   "covariance_abs": check(result["posterior_covariance"], expected_cov, tol["solve"])}
    # These are nonlinear re-evaluations of explicitly linearly shifted
    # constituents. No new PDF grid or evolution is involved.
    component = fit.propagate({"strange": point.numerator.members, "light": point.denominator.members})
    ratio_exact_on_shifted = component["posterior_center"][0] / component["posterior_center"][1]
    z = fit.parameter_shift / np.asarray(fit.basis.native_steps)
    linear_weights = np.r_[1 - z.sum(), z]
    same_grid_members = native_pdf.load().members

    def shifted_xf(pid, x, q):
        return float(linear_weights @ np.fromiter(
            (p.xfxQ(pid, x, q) for p in same_grid_members), dtype=float, count=len(linear_weights)))

    knots = grid_x_knots(pdf.provenance["member_files"][0]["path"])
    full_lumi = integrate_luminosity(definition, shifted_xf, x_knots=knots)
    nonlinear = {
        "description": "ratio and luminosity re-evaluated on linearly shifted PDF constituents",
        "ratio_of_shifted_components": ratio_exact_on_shifted,
        "ratio_difference_from_linearly_propagated_observable": ratio_exact_on_shifted - result["posterior_center"][1],
        "gluon_luminosity_reintegrated": full_lumi["dL_dM2_GeV_minus2"],
        "gluon_luminosity_difference_from_linearly_propagated_observable":
            full_lumi["dL_dM2_GeV_minus2"] - result["posterior_center"][3],
        "reintegrated_luminosity_full_numerics": full_lumi,
    }
    dump(out / "derived.json", {"result": result, "prior_native_sigma": row_native,
                               "prior_lhapdf_max_abs": error_difference,
                               "independent": independent, "nonlinear_diagnostics": nonlinear,
                               "point_ratio": point.as_dict(), "moment": moment.as_dict(),
                               "luminosity": luminosity.as_dict()})
    csv_rows(out / "derived.csv", ["observable", "prior_center", "prior_sigma", "posterior_center",
                                   "posterior_sigma", "native_prior_sigma"], zip(
        result["labels"], result["prior_center"], result["prior_sigma"],
        result["posterior_center"], result["posterior_sigma"], row_native, strict=True))
    return result, obs_matrix


def plot(out, fit, pt, prior_sigma, post_sigma, derived, truth):
    fig, (data, pulls, obs) = plt.subplots(1, 3, figsize=(14, 4.7), layout="constrained")
    center = fit.prior_prediction
    exp_sigma = np.sqrt(np.diag(fit.experimental_covariance))
    data.errorbar(pt, (fit.data/center-1)*100, yerr=exp_sigma/center*100, fmt="o", ms=3,
                  color="#4a4a4a", label="Synthetic data ± exp. σ")
    data.fill_between(pt, -prior_sigma/center*100, prior_sigma/center*100, color="#565656", alpha=.16)
    after = (fit.posterior_prediction/center-1)*100
    data.plot(pt, after, color="#106e83", label="Profiled prediction")
    data.fill_between(pt, after-post_sigma/center*100, after+post_sigma/center*100, color="#106e83", alpha=.22)
    data.axhline(0, color="#565656", ls="--", label="Prior prediction")
    data.set(xscale="log", xlabel=r"$p_T^W$ [GeV]", ylabel="Change relative to prior [%]")
    data.set_xticks([15, 30, 60, 100, 200, 500])
    data.xaxis.set_major_formatter(ScalarFormatter())
    data.xaxis.set_minor_formatter(NullFormatter())
    dirs = fit.basis.direction_ids
    pulls.scatter(dirs, truth, color="#9d5028", marker="x", s=14, label="Injected coordinate")
    pulls.scatter(dirs, fit.parameter_shift, color="#106e83", s=12, label="Profiled coordinate")
    pulls.axhline(0, color="#565656", lw=.8, ls="--")
    pulls.set(xlabel="Published eigenvector direction", ylabel="Gaussian prior coordinates")
    xpos = np.arange(len(derived["labels"]))
    a = np.array(derived["prior_center"])
    obs.errorbar(xpos-.10, np.ones(len(xpos)), np.array(derived["prior_sigma"])/abs(a), fmt="o",
                 capsize=3, color="#565656", label="Prior")
    obs.errorbar(xpos+.10, np.array(derived["posterior_center"])/a,
                 np.array(derived["posterior_sigma"])/abs(a), fmt="o", capsize=3,
                 color="#106e83", label="Profiled")
    obs.set(xticks=xpos, xticklabels=["Strange xf", "Strange ratio", "Gluon moment", "gg luminosity"],
            ylabel="Observable mean ± PDF σ / prior mean")
    obs.tick_params(axis="x", labelrotation=15)
    for panel in (data, pulls, obs):
        panel.legend(frameon=False, fontsize=8)
        panel.grid(axis="y", alpha=.22)
    fig.suptitle("Synthetic-data update of a released Hessian PDF prior")
    fig.savefig(out / "profiling-summary.pdf")
    fig.savefig(out / "profiling-summary.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "profile", "pdf-path", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    os.environ["NNPDF_PROFILE_PATH"] = str(args.profile.resolve(strict=True))
    lhapdf.setPaths([str(args.pdf_path.resolve(strict=True)), *lhapdf.paths()])
    lhapdf.setVerbosity(0)
    root = args.output
    root.mkdir(parents=True)
    config = json.loads(args.config.read_text())
    assert config["schema_version"] == 1 and config["positivity"] == "native"
    (root / "config.json").write_bytes(args.config.read_bytes())
    digest = file_sha256(args.config)
    versions = {"python": platform.python_version(), "lhapdf": lhapdf.version(),
                "validphys": validphys.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
                "matplotlib": matplotlib.__version__}
    dump(root / "preflight.json", {"config_sha256": digest, "versions": versions,
                                   "profile": str(args.profile.resolve()), "profile_sha256": file_sha256(args.profile),
                                   "verifier_sha256": file_sha256(Path(__file__).resolve()),
                                   "lhapdf_paths": lhapdf.paths()})
    start = time.monotonic()
    item, name = config["dataset"], config["prior_pdf"]
    prepared = prepare_nnpdf_dataset(item["name"], **{key: value for key, value in item.items() if key != "name"})
    predictions_ = compare_nnpdf_dataset(prepared, name)
    provenance = predictions_["pdf_inputs"][name]
    for grid in predictions_["dataset"]["fk_tables"]:
        assert grid["header_theory_id"] == item["theoryid"]
        assert all(member["q_min"] <= grid["Q0_GeV"] <= member["q_max"] and
                   member["grid_x_min"] <= grid["x_grid_min"] <= grid["x_grid_max"] <= member["grid_x_max"]
                   for member in provenance["member_settings"])
    assert provenance["data_version"] == config["data_version"] and provenance["positivity"] == config["positivity"]
    result = predictions_["comparisons"][name]
    basis = HessianBasis.gaussian_sigma(Ensemble(**result["ensemble"]))
    vp, native_set, member, checks, native_predictions, lh, raw_vp, harmonized_vp = native_checks(config, prepared, result, basis)
    checks["fk_domain_in_all_member_grids"] = True
    dump(root / "native-checks.json", checks)
    dump(root / "native-inputs.json", {k: v for k, v in predictions_.items() if k != "comparisons"})
    print("native comparison passed", flush=True)

    record, exp, synthetic_predictions, lead, null_directions, rank = synthetic_problem(config, prepared, member, basis)
    dump(root / "synthetic-generation.json", record)
    penalty = np.eye(len(basis.direction_ids))
    d = config["diagnostics"]
    fit = profile_dataset(exp, synthetic_predictions, basis, penalty=penalty, penalty_label=config["penalty"],
                          native_step_limit=d["native_step_limit"], even_fraction_limit=d["even_fraction_limit"])
    dump(root / "profile.json", fit.as_dict())
    truth = np.asarray(record["truth"])
    reconvolution = reconvolve_data_diagnostic(config, prepared, vp, member, fit, truth)
    dump(root / "hadronic-reconvolution.json", reconvolution)
    closure, independent_shift, independent_cov, optimizer = check_solve(config, fit, record, lead, null_directions, rank)
    derived, obs_matrix = derived_observables(config, fit, vp, native_set, provenance, root)
    j = fit.response_matrix
    before = np.sqrt(np.diag(j @ fit.prior_parameter_covariance @ j.T))
    after = np.sqrt(np.diag(j @ fit.posterior_parameter_covariance @ j.T))
    pt = prepared.kinematics["pT"].to_numpy()
    csv_rows(root / "data-predictions.csv",
             ["point_id", "pT_W_GeV", "experimental_reference", "synthetic_data", "synthetic_exp_sigma",
              "prior_prediction", "prior_pdf_sigma", "profiled_prediction", "profiled_pdf_sigma"],
             zip(member.point_ids, pt, prepared.experimental.values, exp.values, np.sqrt(np.diag(exp.covariance)),
                 fit.prior_prediction, before, fit.posterior_prediction, after, strict=True))
    csv_rows(root / "parameter-pulls.csv",
             ["direction_id", "published_member", "native_step", "injected_z", "profiled_z",
              "prior_standardized_pull", "profiled_sigma"],
             zip(basis.direction_ids, (i[0] for i in basis.member_directions), basis.native_steps, truth,
                 fit.parameter_shift, fit.diagnostics["standardized_prior_pulls"],
                 np.sqrt(np.diag(fit.posterior_parameter_covariance)), strict=True))
    np.savez_compressed(
        root / "arrays.npz", native_predictions=native_predictions, point_ids=member.point_ids,
        member_ids=member.member_ids, original_experiment=prepared.experimental.values,
        original_covariance=prepared.experimental.covariance, synthetic_data=exp.values,
        synthetic_covariance=exp.covariance, prior_penalty=penalty, injected_truth=truth,
        direction_ids=basis.direction_ids, native_steps=basis.native_steps, response_matrix=j,
        parameter_shift=fit.parameter_shift, prior_parameter_covariance=fit.prior_parameter_covariance,
        posterior_parameter_covariance=fit.posterior_parameter_covariance, independent_parameter_shift=independent_shift,
        independent_parameter_covariance=independent_cov, independently_optimized_shift=optimizer,
        pdf_observables_members=obs_matrix, pdf_observables_response=np.asarray(derived["linear_response"]),
        lhapdf_sigma=lh, validphys_sigma_raw=raw_vp, validphys_sigma_harmonized=harmonized_vp,
        prior_prediction=fit.prior_prediction, posterior_prediction=fit.posterior_prediction,
        prior_sigma=before, posterior_sigma=after,
    )
    plot(root, fit, pt, before, after, derived, truth)
    assert file_sha256(args.config) == digest
    dump(root / "validation.json", {"status": "passed", "native": checks, "synthetic": closure,
                                     "seconds": time.monotonic()-start,
                                     "max_rss_KiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    main()
