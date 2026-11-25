#!/usr/bin/env python
"""Validate a native noisy HERA fit against the frozen pseudo-experiment."""

import argparse
import gc
import json
from pathlib import Path
import runpy

import lhapdf
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.stats import chi2 as chi2_law
from validphys.api import API
from validphys.calcutils import calc_chi2
from validphys.closuretest.closure_results import delta_chi2_table
from validphys.closuretest.multiclosure import mean_covmat_multiclosure
from validphys.convolution import central_predictions, predictions
from validphys.covmats import sqrt_covmat
from validphys.results import DataResult, ThPredictionsResult, abs_chi2_data

from physics_agent.state.records import sha256, write_json
from physics_agent.tools.pdf_closure import closure_diagnostics

# Reuse the accepted Level-0 model and native-output readers for the same fit architecture.
level0 = runpy.run_path(str(Path(__file__).with_name("analyse-level0-fit.py")))


def point_values(frame, ids, member):
    np.testing.assert_array_equal(frame.index, ids)
    return frame[member].to_numpy()


def estimators_native(ds, fit, pdf, ids, targets, cov, diag, limits):
    """Compare native fixed-covariance readouts and the Level-1 delta provider."""
    law = API.pdf(pdf=targets["law_pdf"])
    filtered_ds = API.dataset(dataset_input=targets["card"]["dataset_inputs"][0],
                              fit=fit.name, use_fitcommondata=True, **level0["dataset_args"](targets["card"]))
    np.testing.assert_array_equal(filtered_ds.cuts.load(), ids)
    lower = sqrt_covmat(cov)
    data = DataResult(filtered_ds, cov, lower)
    np.testing.assert_array_equal(data.central_value, targets["level1"])
    theory = ThPredictionsResult.from_convolution(pdf, ds)
    tstar_theory = ThPredictionsResult.from_convolution(law, ds, central_only=True)
    members = theory.error_members
    n = len(ids)
    raw_mean = members.mean(axis=1)
    np.testing.assert_allclose(raw_mean, diag.mean, atol=1e-12, rtol=1e-11)
    np.testing.assert_array_equal(tstar_theory.central_value, targets["tstar"])
    native_population_cov = mean_covmat_multiclosure([theory])
    np.testing.assert_allclose(native_population_cov,
                               diag.sample_covariance * (members.shape[1]-1) / members.shape[1],
                               atol=limits["covariance_abs"], rtol=limits["covariance_rel"])
    # Run the same-native-statistics class with the exact arithmetic mean as column 0
    # for an apples-to-apples comparison. The actual .dat member 0 is checked separately.
    mean_theory = ThPredictionsResult(np.column_stack([raw_mean, members]), pdf.stats_class)
    native_fit = abs_chi2_data((data, mean_theory))
    native_law = abs_chi2_data((data, tstar_theory))
    native_postfit = abs_chi2_data((data, theory))
    delta_table = delta_chi2_table([[native_fit]], [[native_law]], [fit.name],
                                  [[filtered_ds]], [API.fit(fit=fit.name)], True)
    native_bias = float(calc_chi2(lower, raw_mean-tstar_theory.central_value) / n)
    native_variance = float(np.trace(np.linalg.solve(cov, native_population_cov)) / n)
    native_delta = float(delta_table.iloc[0, 1])
    np.testing.assert_allclose(
        [native_bias, native_variance, native_delta, float(native_fit.central_result)/n,
         float(native_law.central_result)/n],
        [diag.bias, diag.variance, diag.delta_chi2, diag.chi2_mean_vs_level1, diag.chi2_law_vs_level1],
        atol=limits["estimator_abs"], rtol=limits["estimator_rel"],
    )
    np.testing.assert_allclose(np.ravel(native_fit.replica_result.error_members())/n,
                               diag.chi2_members_vs_level1,
                               atol=limits["estimator_abs"], rtol=limits["estimator_rel"])
    return {"bias": native_bias, "variance": native_variance, "delta_chi2_per_point": native_delta,
            "published_member0_chi2_vs_d1_per_point": float(native_postfit.central_result)/n,
            "published_member0_delta_chi2_per_point": float(native_postfit.central_result-native_law.central_result)/n}


def bootstrap_spread(pred, tstar, d1, cov, *, seed, draws):
    rng = np.random.default_rng(seed)
    n, r = len(tstar), len(pred)
    lower = np.linalg.cholesky(cov)
    whitened = solve_triangular(lower, (pred-tstar).T, lower=True).T
    eta = solve_triangular(lower, d1-tstar, lower=True)
    indices = rng.integers(0, r, size=(draws, r))
    samples = whitened[indices]
    center = samples.mean(axis=1)
    stats = {
        "bias": np.sum(center**2, axis=1)/n,
        "variance": np.mean(np.sum((samples-center[:,None,:])**2, axis=2), axis=1)/n,
        "delta": (np.sum((center-eta)**2, axis=1)-eta@eta)/n,
    }
    return {name: np.quantile(values, [.16,.5,.84]).tolist() for name, values in stats.items()}


def split_scores(before, after, own, d1, cov, tr, n3fit, limits):
    axes = {"train": np.flatnonzero(tr), "validation": np.flatnonzero(~tr),
            "all": np.arange(len(d1))}
    result = {}
    for split, index in axes.items():
        result[split] = {}
        for label, prediction in (("network", before), ("evolved", after)):
            result[split][label] = {
                target: level0["chi2_values"](prediction, vec, cov, index)
                for target, vec in (("own", own), ("d1", d1))
            }
        key = {"train":"erf_tr", "validation":"erf_vl", "all":"chi2"}[split]
        target = ("d1" if split == "all" else "own")
        result[split]["native"] = {"field": key, "target": target,
                                   "chi2_per_point": n3fit[key]}
        level0["close"](result[split]["network"][target]["chi2_per_point"], n3fit[key],
                        limits, "native_chi2")
    return result


def stop_reason(metadata, parameters, log):
    if "NaN found, stopping activated" in log:
        return "nonfinite optimization loss"
    epoch = metadata["stop_epoch"]
    if epoch >= parameters["epochs"]:
        return "epoch budget"
    patience = int(parameters["epochs"] * parameters["stopping_patience"])
    if epoch == metadata["best_epoch"] + patience + 2 and metadata["pos_state"] == "POS_PASS":
        return "validation patience"
    return "native stop; see log"


def noise_summary(z, reference, points):
    white = solve_triangular(np.linalg.cholesky(reference), np.atleast_2d(z).T, lower=True).T
    chi2 = (white**2).sum(axis=1)
    qlow, qhigh = chi2_law.ppf([.025,.975], points)
    dof = len(chi2) * points
    return {
        "vectors": len(chi2),
        "chi2_per_point": (chi2/points).tolist(),
        "expected_95_percent_interval_per_vector": [qlow/points, qhigh/points],
        "vectors_outside_95_percent_interval": int(np.sum((chi2 < qlow) | (chi2 > qhigh))),
        "mean_chi2_per_point": float(np.sum(chi2)/dof),
        "expected_95_percent_interval_for_mean": (chi2_law.ppf([.025, .975], dof)/dof).tolist(),
        "whitened_rms": float(np.sqrt(np.mean(white**2))),
    }


def plots(out, points, d1, tstar, c, replicas, mean, sd, d2, sample_ids):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(9, 4.2), layout="constrained")
    sigma = np.sqrt(c.diagonal())
    ax.plot(points, (d1-tstar)/sigma, color="#b76e26", lw=.7, marker=".", ms=3, label="Level-1 data")
    ax.plot(points, (mean-tstar)/sigma, color="#175a87", label="Fit mean")
    ax.fill_between(points, (mean-tstar-sd)/sigma, (mean-tstar+sd)/sigma,
                    color="#175a87", alpha=.2, label="Error members ± sample SD")
    ax.set(xlabel="Original point ID", ylabel="Deviation from law / marginal t₀ σ")
    ax.legend(ncols=3)
    fig.savefig(out / "noisy-closure-residuals.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(sample_ids), figsize=(10,3.5), layout="constrained")
    for i, ax in zip(sample_ids, np.atleast_1d(axes), strict=True):
        j = np.flatnonzero(points == i).item()
        ax.hist(d2[:,j], bins="auto", alpha=.4, color="#c77c32", label="MC pseudodata")
        ax.hist(replicas[:,j], bins="auto", histtype="step", color="#175a87", lw=1.8,
                label="Selected predictions")
        ax.axvline(tstar[j], color="black", lw=1.0, label="Law")
        ax.axvline(d1[j], color="#ae561f", lw=1.0, ls="--", label="Level-1")
        ax.set(title=f"Point {i}", xlabel="Reduced cross section")
    axes[0].set_ylabel("Count")
    axes[-1].legend(fontsize=7)
    fig.savefig(out / "noisy-closure-point-distributions.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4,5.1), layout="constrained")
    image = ax.imshow(np.corrcoef(replicas, rowvar=False), cmap="RdBu_r", vmin=-1, vmax=1,
                      interpolation="nearest")
    fig.colorbar(image, ax=ax, label="Pearson correlation")
    ax.set(xlabel="Point-axis position", ylabel="Point-axis position")
    fig.savefig(out / "prediction-correlation.pdf")
    plt.close(fig)


def veto_outcome(veto, index, integrability, selected):
    masks = [name for name, values in veto.items() if isinstance(values,list) and not values[index]]
    reasons = []
    if "Convergence check" in masks:
        reasons.append({"reason":"native convergence or positivity"})
    for i,value in enumerate(integrability):
        if f"IntegNumber_{i}" in masks:
            reasons.append({"reason":"integrability","index":i,"value":value})
    if not selected and not reasons:
        reasons = [{"reason":name} for name in masks
                   if name == "ChiSquared" or name.startswith("ArcLength_")]
    return {"recorded_false_native_masks":masks,"reasons":reasons}


def fit_analysis(fit, study, prep, output):
    import keras
    from n3fit.backends import set_initial_state

    fits = fit.parent
    card = level0["yaml"](fit / "filter.yml")
    set_initial_state(debug=card.get("debug", False), max_cores=1, double_precision=False)
    data = np.load(prep / "pseudodata.npz", allow_pickle=False)
    ids, tstar, d1, d2, tr = [data[key] for key in ("points","tstar","d1","d2","training")]
    cov = data["Cfit"]
    tol = study["tolerances"]
    ds = API.dataset(dataset_input=card["dataset_inputs"][0], **level0["dataset_args"](card))
    q0 = float(ds.thspec.get_description()["Q0"])
    np.testing.assert_array_equal(ds.cuts.load(), ids)
    planned = study["replicas"]
    state = {r: json.loads((fits / f"train-{r}.json").read_text()) for r in planned}
    completed = [r for r in planned if state[r]["status"] == "completed"]
    failed = sorted(set(planned)-set(completed))
    output.mkdir()
    aliases = level0["fit_readbacks"](fit, output, completed)
    post = fit / "postfit"
    post_map = {int(p.name.rsplit("_",1)[1]): int(p.resolve().name.rsplit("_",1)[1])
                for p in post.glob("replica_*") if p.is_symlink()}
    post_map = dict(sorted(post_map.items()))
    assert len(set(post_map.values())) == len(post_map) and set(post_map.values()) <= set(completed)
    assert list(post_map) == list(range(1, len(post_map)+1))
    valid_veto_order = sorted(completed, key=lambda i: f"replica_{i}")
    veto = json.loads((post / "veto_count.json").read_text())
    assert [r for r, passed in zip(valid_veto_order, veto["Total"], strict=True) if passed] == list(post_map.values())
    lhapdf.pathsPrepend(str(post))
    pdf = API.pdf(pdf=fit.name)
    assert pdf.get_members() == len(post_map)+1
    frame = predictions(ds, pdf)
    np.testing.assert_array_equal(frame.index, ids)
    np.testing.assert_array_equal(frame.columns, [0, *post_map])
    post_values = frame.to_numpy().T
    training_values = {r: d2[np.flatnonzero(data["members"]==r).item()] if card["genrep"] else d1 for r in planned}
    metrics, net_predictions, evolved_predictions, actual_data = {}, {}, {}, {}
    for r in completed:
        replica = fit / "nnfit" / f"replica_{r}"
        meta = json.loads((replica / (fit.name+".json")).read_text())
        own = training_values[r]
        axes = level0["split_axis"](replica, r, ids, own)
        np.testing.assert_array_equal(axes["train"], np.flatnonzero(tr))
        np.testing.assert_array_equal(axes["validation"], np.flatnonzero(~tr))
        actual_data[r] = level0["tsv"](level0["member_file"](replica,"pseudodata_table.csv"))[f"replica {r}"].to_numpy()
        network = level0["load_network"](card,q0,r,replica/card["save"])
        before = point_values(central_predictions(ds,network),ids,0)
        after = point_values(central_predictions(ds,API.pdf(pdf=aliases[r])),ids,0)
        level0["close"](after,before,tol,"grid_readback")
        selected = next((x for x,y in post_map.items() if y==r), None)
        if selected is not None:
            np.testing.assert_allclose(post_values[selected],after,atol=2e-14,rtol=2e-14)
        boundary = level0["check_boundary"](fit,network,lhapdf.mkPDF(aliases[r],0),q0,tol,r)
        metrics[r] = {"status":"optimized", "member":selected,
            "postfit":veto_outcome(veto,valid_veto_order.index(r),meta["integrability"],selected is not None),
            "best_epoch_zero_based":meta["best_epoch"], "stop_epoch":meta["stop_epoch"],
            "stop_reason":stop_reason(meta,card["parameters"],(fits/f"train-{r}.log").read_text()),
            "pos_state":meta["pos_state"], "scores":split_scores(before,after,own,d1,cov,tr,meta,tol),
            "max_abs_prediction_export_delta":float(np.max(np.abs(after-before))),
            "boundary_readback":boundary, "weight_sha256":sha256(replica/card["save"])}
        net_predictions[r], evolved_predictions[r] = before,after
        central_predictions.cache_clear()
        del network
        keras.backend.clear_session()
        gc.collect()
    for r in failed:
        metrics[r] = {"status":"interface_or_training_failed","stage_record":state[r]}
    selected_values = post_values[1:]
    arithmetic_mean = selected_values.mean(axis=0)
    level0["close"](post_values[0],arithmetic_mean,tol,"grid_readback")
    np.savez(output/"predictions.npz",points=ids,planned_members=planned,train_members=completed,
             selected_members=list(post_map.values()),postfit_members=list(post_map),
             predictions_network=np.stack([net_predictions[r] for r in completed]),
             predictions_evolved=np.stack([evolved_predictions[r] for r in completed]),
             actual_pseudodata=np.stack([actual_data[r] for r in completed]),
             selected_predictions=selected_values,postfit_central=post_values[0])
    statistics = None
    if len(post_map) >= 2:
        diag = closure_diagnostics(selected_values,tstar,d1,cov,point_ids=ids,
                   member_ids=list(post_map.values()),covariance_ids=ids,covariance_label=study["covariance"]["reference"])
        native = estimators_native(ds,fit,pdf,ids,{"law_pdf":study["law_pdf"],"card":card,
                                   "level1":d1,"tstar":tstar},cov,diag,tol)
        lo,hi = np.quantile(selected_values,[.16,.84],axis=0)
        np.savez(output/"statistics.npz",point_ids=ids,member_ids=diag.member_ids,
                 mean=diag.mean,std=diag.sample_stddev,sample_covariance=diag.sample_covariance,
                 correlation=diag.correlation,p16=lo,p84=hi)
        statistics = {
            "bias":diag.bias,"variance":diag.variance,"delta_chi2_per_point":diag.delta_chi2,
            "chi2_mean_vs_d1_per_point":diag.chi2_mean_vs_level1,
            "chi2_law_vs_d1_per_point":diag.chi2_law_vs_level1,
            "bias_over_variance":diag.bias/diag.variance if diag.variance>0 else None,
            "sample_covariance_rank":int(np.linalg.matrix_rank(diag.sample_covariance)),
            "fraction_of_points_law_inside_pointwise_p16_p84":float(np.mean((lo<=tstar)&(tstar<=hi))),
            "member_bootstrap_p16_p50_p84":bootstrap_spread(selected_values,tstar,d1,cov,
                    seed=study["seeds"]["bootstrap"],draws=study["bootstrap_draws"]),
            "native":native,
        }
        sample_ids = study["diagnostic_point_ids"]
        points = []
        for point in sample_ids:
            j = np.flatnonzero(ids==point).item()
            points.append({"id":point,"tstar":tstar[j],"d1":d1[j],"mean":diag.mean[j],
                      "std":diag.sample_stddev[j],"p16":lo[j],"p84":hi[j]})
        pd.DataFrame(points).to_csv(output/"representative-points.csv",index=False)
        plots(output,ids,d1,tstar,cov,selected_values,diag.mean,diag.sample_stddev,d2,sample_ids)
    all_rows = np.arange(len(ids))
    center_scores = {
        name: level0["chi2_values"](post_values[0],data,cov,all_rows)
        for name,data in (("d1",d1),("tstar",tstar))
    }
    write_json(output/"metrics.json",{
        "level":study["level"],"planned_count":len(planned),"trained":completed,"failed_training":failed,
        "vetoed":sorted(set(completed)-set(post_map.values())),"postfit_mapping":post_map,
        "minimum_statistics_members":study["minimum_science_members"],
        "minimum_statistics_members_met":len(post_map)>=study["minimum_science_members"],
        "prediction_checks":"passed","max_abs_member0_minus_arithmetic_mean":float(np.max(np.abs(post_values[0]-arithmetic_mean))),
        "members":metrics,"statistics":statistics,"published_member0_scores":center_scores,
        "noise":{"d1_minus_tstar":noise_summary(d1-tstar,data["C1"],len(ids)),
                 "d2_minus_d1":noise_summary(d2-d1,data["C2"],len(ids)) if card["genrep"] else None},
    })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pretrain", type=Path,
                   help="Default is results/pretrain next to the study's inputs directory.")
    a = p.parse_args()
    prep = a.pretrain or a.study.parent.parent / "results/pretrain"
    fit_analysis(a.fit.resolve(),json.loads(a.study.read_text()),prep,a.output.resolve())


if __name__ == "__main__":
    main()
