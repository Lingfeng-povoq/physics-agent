"""Validate one-step reweighting on native data and a preregistered synthetic update."""

import argparse
import csv
from hashlib import sha256
import importlib.metadata
import json
import math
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
from scipy.special import logsumexp, xlogy
import validphys
from validphys.convolution import predictions
from validphys.results import abs_chi2_data
from validphys.reweighting import effective_number_of_replicas, nnpdf_weights

from physics_agent.state.records import sha256 as file_sha256
from physics_agent.tools.dataset_comparison import ExperimentalData, MemberPredictions, compare_dataset
from physics_agent.tools.lhapdf_derived import LHAPDFEnsemble
from physics_agent.tools.nnpdf import dataset_arguments, local_api
from physics_agent.tools.nnpdf_comparison import compare_nnpdf_dataset, prepare_nnpdf_dataset
from physics_agent.tools.pdf_derived import Ensemble, MemberValues
from physics_agent.tools.pdf_luminosity import Luminosity, symmetric_pair
from physics_agent.tools.pdf_reweighting import ReplicaPosterior


class ReplicaOnlyStats:
    """Expose the same native replica-only array through both provider attributes."""

    def __init__(self, native_stats):
        self.data = native_stats.error_members()

    def error_members(self):
        return self.data


def dump(path, record):
    with path.open("x") as out:
        json.dump(record, out, indent=2, allow_nan=False)
        out.write("\n")


def rows(path, header, values):
    with path.open("x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(values)


def check(actual, reference, tolerance):
    a, b = np.asarray(actual), np.asarray(reference)
    assert a.shape == b.shape
    np.testing.assert_allclose(a, b, **tolerance, equal_nan=False)
    return float(np.max(np.abs(a - b)))


def independent_chi2(covariance, data, predictions_array):
    residual = predictions_array - data[:, None]
    return np.einsum("im,im->m", residual, np.linalg.solve(covariance, residual))


def reference_weights(chi2, n_data, likelihood):
    logl = -np.asarray(chi2[1:]) / 2
    if likelihood == "nnpdf_chi":
        logl = logl + ((n_data - 1) / 2) * np.log(chi2[1:])
    return np.exp(logl - logsumexp(logl))


def verify_native(config, out, prepared, result):
    name, tol = config["prior_pdf"], config["tolerances"]
    args = dataset_arguments({
        "pdfs": [name],
        "dataset_input": {"dataset": config["dataset"], "variant": config["variant"], "cfac": config["cfactors"]},
        "theoryid": config["theoryid"], "use_cuts": config["cuts"], "use_t0": False,
    }) | {"use_pdferr": False}
    api = local_api()
    spec = api.dataset(**args)
    selected = tuple(int(i) for i in spec.cuts.load())
    assert selected == tuple(config["point_ids"]) == tuple(result["point_ids"]) == prepared.experimental.point_ids
    native_pdf = api.pdf(pdf=name)
    member_ids = [int(p.memberID) for p in native_pdf.load().members]
    assert member_ids == result["member_ids"] == list(range(101))
    prediction_frame = predictions(spec, native_pdf)
    assert list(prediction_frame.index) == list(selected) and list(prediction_frame.columns) == member_ids
    assert list(spec.load_commondata().central_values.index) == [i + 1 for i in selected]
    data_result, th_result = api.results(**args)
    native = abs_chi2_data((data_result, th_result))
    native_chi = np.asarray(native.replica_result.data).ravel()
    replicas = np.asarray(native.replica_result.error_members()).ravel()
    assert native.ndata == len(selected) == 16 and native_chi.size == len(member_ids)
    assert np.array_equal(native_chi[1:], replicas)
    c, y, p = map(np.asarray, (result["covariance"], result["data"], result["predictions"]))
    reference = independent_chi2(c, y, p)
    group = result["groups"]["all"]
    totals = np.array([group["chi2_members"][i] for i in member_ids])
    posterior = ReplicaPosterior.from_dataset_comparison(result, likelihood="nnpdf_chi")
    assert posterior.n_data == native.ndata and len(posterior.probabilities) == len(replicas)
    assert posterior.chi2.values == tuple(totals)
    assert list(posterior.as_dict()["weights_sum_to_one"]) == member_ids[1:]
    checks = {
        "data_absolute_difference": check(y, data_result.central_value, tol["prediction"]),
        "covariance_absolute_difference": check(c, data_result.covmat, tol["covariance"]),
        "convolution_absolute_difference": check(p, prediction_frame, tol["prediction"]),
        "raw_prediction_absolute_difference": check(p, th_result.rawdata, tol["prediction"]),
        "total_chi2_absolute_difference": check(totals, native_chi, tol["chi2"]),
        "independent_chi2_absolute_difference": check(totals, reference, tol["chi2"]),
        "native_member0_chi2_absolute_difference": check(totals[0], native.central_result, tol["chi2"]),
    }

    # In 4.1.6 nnpdf_weights_numerator allocates from error_members(),
    # then adds .data. An ordinary MCStats includes member 0 only in .data.
    # The view transports the native replica-only totals without changing them.
    try:
        untranslated = nnpdf_weights([native])
    except ValueError as error:
        if "broadcast" not in str(error):
            raise
        checks["native_unadapted_provider_error"] = str(error)
    else:
        assert list(untranslated.index) == member_ids[1:]
        checks["native_unadapted_provider_error"] = None
    packet = native._replace(replica_result=ReplicaOnlyStats(native.replica_result))
    native_weights = nnpdf_weights([packet])
    assert list(native_weights.index) == member_ids[1:]
    weights = native_weights.to_numpy().ravel()
    assert math.isclose(float(weights.sum()), 1, rel_tol=0, abs_tol=5e-15)
    native_neff = float(effective_number_of_replicas(weights))
    diagnostics = posterior.diagnostics()
    checks.update({
        "native_weight_absolute_difference": check(posterior.probabilities, weights, tol["weights"]),
        "native_neff_absolute_difference": check(diagnostics["entropy_effective_replicas"], native_neff, tol["neff"]),
        "native_entropy_neff": native_neff,
        "project_diagnostics": diagnostics,
        "n_data": len(selected), "member_ids": member_ids, "point_ids": list(selected),
        "commondata_entries": [i + 1 for i in selected],
        "chi2_kind": "total quadratic form",
        "scope": "numerical interface comparison using measured W+jet data",
    })
    wrong_nd = reference_weights(native_chi / native.ndata, native.ndata, "nnpdf_chi")
    checks["chi2_per_point_negative_control_max_weight_delta"] = float(np.max(abs(wrong_nd - weights)))
    assert checks["chi2_per_point_negative_control_max_weight_delta"] > 1e-5
    rows(out / "native-weights.csv",
         ["member_id", "project_total_chi2", "native_total_chi2", "independent_total_chi2",
          "project_probability", "native_probability", "probability_delta"],
         [([0, totals[0], native_chi[0], reference[0], "", "", ""])] +
         [(i, totals[i], native_chi[i], reference[i], posterior.probabilities[i-1],
           weights[i-1], posterior.probabilities[i-1] - weights[i-1]) for i in member_ids[1:]])
    dump(out / "native-checks.json", checks)
    dump(out / "native-posterior.json", posterior.as_dict())
    return checks


def row_stats(probabilities, observable):
    values = np.asarray(observable.values[1:])
    posterior_mean = float(probabilities @ values)
    return {
        "prior_member0": observable.values[0], "prior_mean": float(np.mean(values)),
        "prior_std_ddof0": float(np.std(values, ddof=0)), "posterior_mean": posterior_mean,
        "posterior_std": float(np.sqrt(probabilities @ (values - posterior_mean)**2)),
    }


def study_synthetic(config, out, prepared, compared, provenance):
    fixed, tol = config["synthetic"], config["tolerances"]
    members, ids = compared["member_ids"], compared["point_ids"]
    ensemble = Ensemble(**compared["ensemble"])
    c = np.asarray(compared["covariance"])
    p = np.asarray(compared["predictions"])
    truth_member = fixed["truth_member_id"]
    assert truth_member in members[1:] and fixed["bit_generator"] == "PCG64"
    generator = np.random.Generator(np.random.PCG64(fixed["seed"]))
    z = generator.standard_normal(len(ids))
    truth = p[:, members.index(truth_member)]
    synthetic = truth + np.linalg.cholesky(c) @ z
    generation_record = {
        "label": fixed["label"], "generation": fixed["generation"], "seed": fixed["seed"],
        "bit_generator": fixed["bit_generator"], "truth_member_id": truth_member,
        "point_ids": ids, "commondata_entries": [int(i) + 1 for i in ids],
        "source_dataset_identity": prepared.experimental.identity, "prior": compared["ensemble"],
        "covariance": config["covariance"], "standard_normal_draw": z.tolist(),
        "truth_prediction": truth.tolist(), "synthetic_data": synthetic.tolist(),
        "methods": fixed["likelihoods"], "support_flags": fixed["support_flags"],
    }
    identity = "synthetic:sha256:" + sha256(
        json.dumps(generation_record, sort_keys=True).encode() + c.astype("<f8").tobytes()
    ).hexdigest()
    generation_record["identity"] = identity
    dump(out / "synthetic-generation.json", generation_record)
    exp = ExperimentalData(identity, ids, synthetic, ids, c, "fixed registered experimental covariance as noise model")
    prediction = MemberPredictions(identity, ensemble, ids, members, p)
    comparison = compare_dataset(exp, prediction)
    archived = json.loads(json.dumps(comparison, allow_nan=False))
    total = np.array([comparison["groups"]["all"]["chi2_members"][i] for i in members])
    independent_total = independent_chi2(c, synthetic, p)
    independent_diff = check(total, independent_total, tol["chi2"])
    truth_chi2 = check(total[truth_member], z @ z, tol["chi2"])
    permuted = MemberPredictions(identity, ensemble, ids[::-1], members[::-1], p[::-1, ::-1])
    shuffled = compare_dataset(exp, permuted)
    permuted_diff = check([shuffled["groups"]["all"]["chi2_members"][i] for i in members], total, tol["chi2"])

    pdf = LHAPDFEnsemble(config["prior_pdf"], data_version=config["prior_data_version"], positivity=config["positivity"])
    assert pdf.ensemble == ensemble and pdf.provenance["member_sha256"] == provenance["member_sha256"]
    pt = config["observables"]["point_ratio"]
    coefs = [{int(k): v for k, v in pt[x].items()} for x in ("numerator", "denominator")]
    point = pdf.point_ratio(*coefs, x=pt["x"], Q_GeV=pt["Q_GeV"], convention=pt["convention"], denominator_rtol=1e-8)
    assert point.ratio.complete and not point.ratio.near_zero_denominator_members
    l = config["observables"]["gg_luminosity"]
    lumi = pdf.luminosity(Luminosity(l["sqrts_GeV"], l["mass_GeV"], symmetric_pair(21, 21)),
                          normalization=l["normalization"])
    assert lumi.members.ensemble == ensemble and not lumi.definition["x_outside_grid_members"]
    dump(out / "point-ratio.json", point.as_dict())
    dump(out / "luminosity.json", lumi.as_dict())

    names = {"strange_sea_point_ratio": point.ratio.as_observable(), "gg_luminosity": lumi.members}
    for i, pid in enumerate(ids):
        names[f"prediction_point_{pid}"] = MemberValues(ensemble, dict(zip(members, p[i, :], strict=True)))

    result, weight_vectors, check_log = {}, {}, {}
    predictions_out = []
    pure_draw = {
        "truth_chi2": float(total[truth_member]), "chi2_min_replicas": float(total[1:].min()),
        "chi2_replica_quantiles_16_50_84": np.quantile(total[1:], [.16, .50, .84]).tolist(),
        "replicas_at_or_below_truth_chi2": int(np.count_nonzero(total[1:] <= total[truth_member])),
        "raw_synthetic_points_outside_prior_prediction_range": [
            ids[i] for i in np.flatnonzero((synthetic < p[:, 1:].min(axis=1)) |
                                           (synthetic > p[:, 1:].max(axis=1)))],
        "truth_known_in_prior": True,
    }
    foreign = LHAPDFEnsemble(config["prior_pdf"], data_version=config["prior_data_version"], positivity="signed")
    foreign_obs = foreign.point(coefs[0], pt["x"], pt["Q_GeV"]).members
    for likelihood in fixed["likelihoods"]:
        post = ReplicaPosterior.from_dataset_comparison(archived, likelihood=likelihood)
        assert post.ensemble == ensemble and post.n_data == len(ids)
        assert list(post.as_dict()["weights_sum_to_one"]) == members[1:]
        weights = np.array(post.probabilities)
        assert np.isfinite(weights).all() and (weights >= 0).all()
        assert math.isclose(float(weights.sum()), 1, rel_tol=0, abs_tol=5e-15)
        ref = reference_weights(total, len(ids), likelihood)
        weight_vectors[likelihood] = (weights, ref)
        diagnostics = post.diagnostics()
        checks = {
            "independent_weights_max_abs": check(weights, ref, tol["weights"]),
            "independent_entropy_neff_abs": check(diagnostics["entropy_effective_replicas"], np.exp(-np.sum(xlogy(ref, ref))), tol["neff"]),
            "independent_kish_neff_abs": check(diagnostics["kish_effective_replicas"], 1 / (ref @ ref), tol["neff"]),
            "independent_stats_max_abs": 0.0,
            "wrong_identity_rejected": False,
        }
        # Changing the evaluation policy changes the ensemble identifier even
        # when a particular grid happens to have native ForcePositive=0.
        try:
            post.summarize(foreign_obs)
        except ValueError as error:
            assert "same verified prior ensemble" in str(error)
            checks["wrong_identity_rejected"] = True
        assert checks["wrong_identity_rejected"]

        if likelihood == "gaussian_vector":
            shifted = MemberValues(ensemble, {i: total[i] + 2000 for i in members})
            stress = ReplicaPosterior(shifted, n_data=len(ids), likelihood=likelihood)
            checks["gaussian_common_log_offset_weight_difference"] = check(stress.probabilities, weights, tol["weights"])

        tables = {}
        for label, values in names.items():
            summary = post.summarize(values)
            direct = row_stats(ref, values)
            for k, expected in direct.items():
                checks["independent_stats_max_abs"] = max(checks["independent_stats_max_abs"],
                                                         check(summary[k], expected, tol["moments"]))
            v = np.asarray(values.values[1:])
            order = np.argsort(v)
            pos = order[ref[order] > 0]
            cdf = np.cumsum(ref[pos])
            probabilities = (.16, .5, .84)
            quantiles = post.quantiles(values, probabilities)
            for q, k in zip(probabilities, np.searchsorted(cdf, probabilities), strict=True):
                assert quantiles[q] == v[pos[k]]
            tables[label] = {**summary, "posterior_quantiles": quantiles}
            if label.startswith("prediction_point_"):
                predictions_out.append((likelihood, int(label.split("_")[-1]), *direct.values(),
                                        *quantiles.values()))

        first, second = names["strange_sea_point_ratio"], names["gg_luminosity"]
        v, w = np.asarray(first.values[1:]), np.asarray(second.values[1:])
        covariance = post.covariance(first, second)
        checks["independent_derived_covariance_abs"] = check(covariance, ref @ ((v - ref @ v) * (w - ref @ w)), tol["moments"])
        flags = fixed["support_flags"]
        triggered = []
        for name, test in (
            ("low_entropy_neff", diagnostics["entropy_effective_replicas"] < flags["entropy_neff_below"]),
            ("low_kish_neff", diagnostics["kish_effective_replicas"] < flags["kish_neff_below"]),
            ("concentrated_weight", diagnostics["max_probability"] > flags["max_probability_above"]),
        ):
            if test:
                triggered.append(name)
        result[likelihood] = {
            "diagnostics": diagnostics, "summary": tables, "derived_covariance": covariance,
            "support": {"truth_weight": float(weights[truth_member - 1]),
                        "top5_weight_sum": float(np.sort(weights)[-5:].sum()),
                        "positive_weights": int(np.count_nonzero(weights)), "flags_triggered": triggered},
        }
        check_log[likelihood] = checks
        dump(out / f"synthetic-posterior-{likelihood}.json", post.as_dict())

    rows(out / "synthetic-prediction-statistics.csv",
         ["likelihood", "point_id", "prior_member0", "prior_mean", "prior_population_std",
          "posterior_mean", "posterior_population_std", "posterior_q16", "posterior_q50", "posterior_q84"],
         predictions_out)
    rows(out / "synthetic-weights.csv",
         ["member_id", "total_chi2", "gaussian_vector", "gaussian_independent", "nnpdf_chi", "nnpdf_independent"],
         [(0, total[0], "", "", "", "")] +
         [(i, total[i], *(v[i - 1] for method in ("gaussian_vector", "nnpdf_chi") for v in weight_vectors[method]))
          for i in members[1:]])
    np.savez_compressed(out / "synthetic-arrays.npz", point_ids=ids, member_ids=members, predictions=p,
                        data=synthetic, covariance=c, truth=truth, z=z, total_chi2=total,
                        independent_total_chi2=independent_total, strange_sea_point_ratio=point.ratio.values, gg_luminosity=lumi.members.values)
    summary = {"checks": check_log, "independent_total_chi2_abs": independent_diff,
               "truth_chi2_vs_gaussian_draw_abs": truth_chi2,
               "permuted_axes_chi2_abs": permuted_diff, "prior_support": pure_draw, "methods": result}
    dump(out / "synthetic-summary.json", summary)
    figure(out, prepared, synthetic, truth, c, result, weight_vectors)
    return summary


def figure(out, prepared, synthetic, truth, covariance, result, weight_vectors):
    pt = prepared.kinematics["pT"].to_numpy()
    points = prepared.experimental.point_ids
    methods = (("gaussian_vector", "Gaussian vector", "#126782"),
               ("nnpdf_chi", "NNPDF chi shell", "#a54a20"))
    prior = np.array([result["gaussian_vector"]["summary"][f"prediction_point_{i}"]["prior_mean"] for i in points])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
    left, mid, right = axes
    left.errorbar(pt, synthetic/prior, np.sqrt(np.diag(covariance))/prior, fmt="o", markersize=3,
                  color="#444444", label="Synthetic data ± exp. σ")
    left.plot(pt, truth/prior, ls=":", c="#666666", label="Generating member")
    left.axhline(1, color="#111111", lw=1, ls="--", label="Prior mean")
    prior_sd = np.array([result["gaussian_vector"]["summary"][f"prediction_point_{i}"]["prior_std_ddof0"]
                         for i in points]) / prior
    left.fill_between(pt, 1-prior_sd, 1+prior_sd, color="#999999", alpha=.16)
    nrep = len(weight_vectors["gaussian_vector"][0])
    for method, label, color in methods:
        rows_ = [result[method]["summary"][f"prediction_point_{i}"] for i in points]
        center = np.array([x["posterior_mean"] for x in rows_])/prior
        interval = np.array([x["posterior_std"] for x in rows_])/prior
        left.plot(pt, center, color=color, label=label, lw=1.3)
        left.fill_between(pt, center-interval, center+interval, color=color, alpha=.15)
        mid.scatter(np.arange(1, nrep + 1), weight_vectors[method][0], color=color, s=10, label=label)
    left.set(xscale="log", xlabel=r"$p_T^W$ [GeV]", ylabel="Relative to prior prediction mean")
    left.set_xticks([15, 30, 60, 100, 200, 500])
    left.xaxis.set_major_formatter(ScalarFormatter())
    left.xaxis.set_minor_formatter(NullFormatter())
    mid.axhline(1/nrep, color="#555555", ls="--", label="Uniform prior")
    mid.set(xlabel="Original replica ID", ylabel="Normalized probability")
    x = np.arange(2)
    columns = ("strange_sea_point_ratio", "gg_luminosity")
    prior_rel = [result["gaussian_vector"]["summary"][k]["prior_std_ddof0"] /
                 abs(result["gaussian_vector"]["summary"][k]["prior_mean"]) for k in columns]
    right.errorbar(x-.20, [1, 1], prior_rel, fmt="o", capsize=3, color="#555555", label="Prior")
    for j, (method, label, color) in enumerate(methods):
        stats = [result[method]["summary"][k] for k in columns]
        right.errorbar(x+j*.2, [s["posterior_mean"]/s["prior_mean"] for s in stats],
                       [s["posterior_std"]/abs(s["prior_mean"]) for s in stats],
                       fmt="o", color=color, capsize=3, label=label)
    right.axhline(1, color="#555555", ls="--", lw=.8)
    right.set(xticks=x, xticklabels=["Strange sea ratio", "gg luminosity"], ylabel="Mean ± PDF spread / prior mean")
    for ax in axes:
        ax.legend(frameon=False, fontsize=7)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Synthetic-data update of a 100-replica NNPDF3.1 prior")
    fig.savefig(out / "synthetic-reweighting.png", dpi=170)
    fig.savefig(out / "synthetic-reweighting.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--pdf-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ["NNPDF_PROFILE_PATH"] = str(args.profile.resolve(strict=True))
    lhapdf.setPaths([str(args.pdf_path.resolve(strict=True)), *lhapdf.paths()])
    lhapdf.setVerbosity(0)
    out = args.output
    out.mkdir(parents=True)
    config = json.loads(args.config.read_text())
    assert config["schema_version"] == 1 and config["positivity"] == "native"
    digest = file_sha256(args.config)
    checked_source = Path(__file__).resolve()
    provider_source = Path(validphys.__file__).parent / "reweighting.py"
    versions = {"python": platform.python_version(), "validphys": validphys.__version__,
                "lhapdf": lhapdf.version(), "numpy": np.__version__, "scipy": scipy.__version__,
                "matplotlib": matplotlib.__version__, "reportengine": importlib.metadata.version("reportengine")}
    dump(out / "preflight.json", {"configuration_sha256": digest, "profile_sha256": file_sha256(args.profile),
                                 "verifier_sha256": file_sha256(checked_source), "versions": versions,
                                 "validphys_reweighting_source_sha256": file_sha256(provider_source),
                                 "lhapdf_paths": lhapdf.paths(), "profile": os.environ["NNPDF_PROFILE_PATH"]})
    (out / "config.json").write_bytes(args.config.read_bytes())
    start = time.monotonic()
    name = config["prior_pdf"]
    prepared = prepare_nnpdf_dataset(config["dataset"], theoryid=config["theoryid"], variant=config["variant"],
                                     unit=config["unit"], cfactors=config["cfactors"], cuts=config["cuts"],
                                     point_ids=config["point_ids"])
    bound = compare_nnpdf_dataset(prepared, name)
    provenance = bound["pdf_inputs"][name]
    assert provenance["positivity"] == config["positivity"] and provenance["data_version"] == config["prior_data_version"]
    inputs = {key: value for key, value in bound.items() if key != "comparisons"}
    dump(out / "native-inputs.json", inputs)
    compared = bound["comparisons"][name]
    np.savez_compressed(out / "native-arrays.npz", data=compared["data"], covariance=compared["covariance"],
                        predictions=compared["predictions"], point_ids=compared["point_ids"], member_ids=compared["member_ids"])
    native = verify_native(config, out, prepared, compared)
    first = time.monotonic() - start
    synthetic = study_synthetic(config, out, prepared, compared, provenance)
    assert file_sha256(args.config) == digest
    dump(out / "validation.json", {"status": "passed", "versions": versions, "native": native,
                                   "synthetic": {key: value for key, value in synthetic.items() if key != "methods"},
                                   "native_seconds": first, "total_seconds": time.monotonic() - start,
                                   "max_rss_KiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    main()
