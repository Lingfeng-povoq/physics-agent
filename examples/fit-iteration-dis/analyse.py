"""Recover real-data fit scores from saved weights, pseudodata and grids."""

import argparse
import gc
import json
from pathlib import Path
import runpy

import lhapdf
import numpy as np
import pandas as pd
from validphys.api import API
from validphys.convolution import central_predictions, predictions

from physics_agent.state.records import sha256
from preflight import datasets_for, yaml

# Reuse the accepted native saved-weight and export-boundary readers. The
# multi-dataset axes, target definitions and real-data checks below are new.
level0 = runpy.run_path(str(Path(__file__).resolve().parents[1]/"analyse-level0-fit.py"))


def read_pseudodata(directory, replica, axis, expected, mask):
    for suffix, selected in (("pseudodata_table.csv", np.ones(len(axis), dtype=bool)),
                             ("training_pseudodata.csv", mask),
                             ("validation_pseudodata.csv", ~mask)):
        (path,) = directory.glob("*"+suffix)
        frame = pd.read_csv(path, sep="\t", index_col=[0,1,2])
        assert frame.index.equals(axis[selected]), path
        np.testing.assert_allclose(frame[f"replica {replica}"], expected[selected], rtol=1e-13, atol=1e-14)
        if suffix == "pseudodata_table.csv":
            result = frame[f"replica {replica}"].to_numpy()
    return result


def convolve(datasets, pdf, axes, *, central):
    pieces = []
    for ds in datasets:
        frame = (central_predictions if central else predictions)(ds, pdf)
        np.testing.assert_array_equal(frame.index, axes[ds.name])
        pieces.append(frame.to_numpy().T)
    result = np.concatenate(pieces, axis=1)
    return result[0] if central else result


def selection(fit, planned):
    post = fit/"postfit"
    mapping = {
        int(p.name.rsplit("_",1)[1]): int(p.resolve().name.rsplit("_",1)[1])
        for p in post.glob("replica_*") if p.is_symlink()
    }
    mapping = dict(sorted(mapping.items()))
    assert list(mapping) == list(range(1,len(mapping)+1))
    ordered = sorted(planned,key=lambda r: f"replica_{r}")
    veto = json.loads((post/"veto_count.json").read_text())
    accepted = [r for r, keep in zip(ordered,veto["Total"],strict=True) if keep]
    assert list(mapping.values()) == accepted
    flags = {r:[name for name, status in veto.items() if isinstance(status,list)
                and not status[i] and name!="Total"] for i,r in enumerate(ordered)}
    return mapping, flags


def stop_reason(log, meta, parameters):
    if "NaN found, stopping activated" in log:
        return "nonfinite optimization loss"
    if meta["stop_epoch"] >= parameters["epochs"]:
        return "epoch budget"
    patience = int(parameters["epochs"]*parameters["stopping_patience"])
    if meta["stop_epoch"] == meta["best_epoch"] + patience + 2 and meta["pos_state"] == "POS_PASS":
        return "validation patience"
    return "native early stop; see training log"


def analyse(fit, prep, reference, study, out):
    import keras
    from n3fit.backends import set_initial_state

    card = yaml(fit/"filter.yml")
    set_initial_state(debug=card.get("debug",False), max_cores=1, double_precision=False)
    datasets = datasets_for(card)
    q0 = float(datasets[0].thspec.get_description()["Q0"])
    with np.load(prep/"pretrain.npz") as local:
        inputs = dict(local)
    with np.load(reference/"pretrain.npz") as common:
        for key in ("dataset","point_id","experiment","experimental_data"):
            np.testing.assert_array_equal(inputs[key],common[key])
        cov_common = common["fitting_covariance"]
        t0_common = common["t0_prediction"]
    cov = inputs["fitting_covariance"]
    real = inputs["experimental_data"]
    axis = pd.MultiIndex.from_arrays([inputs[k] for k in ("experiment","dataset","point_id")])
    axes = {ds.name:inputs["point_id"][inputs["dataset"]==ds.name] for ds in datasets}
    planned = list(map(int, inputs["replica_id"]))
    assert planned == study["replicas"]
    out.mkdir(parents=True, exist_ok=False)
    diagnostic_pdfs = level0["fit_readbacks"](fit, out, planned)
    mapping, flags = selection(fit, planned)
    accepted_pdf = API.pdf(pdf=fit.name)
    assert accepted_pdf.get_members() == len(mapping)+1
    post_values = convolve(datasets,accepted_pdf,axes,central=False)

    def score(p,y,indices,covariance=cov):
        return level0["chi2_values"](p,y,covariance,indices)["chi2_per_point"]

    full = np.arange(len(real))
    own_pseudo, network_pred, evolved_pred, metrics = [], [], [], {}
    tol = study["tolerances"]
    for i,r in enumerate(planned):
        rep = fit/"nnfit"/f"replica_{r}"
        meta = json.loads((rep/f"{fit.name}.json").read_text())
        mask = inputs["training_mask"][i]
        actual = read_pseudodata(rep,r,axis,inputs["expected_pseudodata"][i],mask)
        weights = rep/card["save"]
        net = level0["load_network"](card,q0,r,weights)
        before = convolve(datasets,net,axes,central=True)
        after = convolve(datasets,API.pdf(pdf=diagnostic_pdfs[r]),axes,central=True)
        # Retain the preset off-node comparison even if the LHAPDF interpolant
        # differs from the direct network by more than the node-scale tolerance.
        delta = after-before
        off_node = np.isclose(after,before,atol=tol["grid_readback_abs"],
                              rtol=tol["grid_readback_rel"])
        member = next((j for j,origin in mapping.items() if origin==r),None)
        if member is not None:
            np.testing.assert_allclose(post_values[member],after,atol=2e-14,rtol=2e-14)
        pdf = lhapdf.mkPDF(diagnostic_pdfs[r],0)
        boundary = level0["check_boundary"](fit,net,pdf,q0,tol,r)
        tr, vl = np.flatnonzero(mask),np.flatnonzero(~mask)
        scores = {
            "erf_tr":score(before,actual,tr), "erf_vl":score(before,actual,vl),
            "chi2":score(before,real,full), "pseudo_full":score(before,actual,full),
            "common_real_full":score(after,real,full,cov_common),
        }
        for metric in ("erf_tr","erf_vl","chi2"):
            level0["close"](scores[metric],meta[metric],tol,"native_chi2")
        constraint = level0["penalty_results"](card,net,meta["best_epoch"])
        metrics[r] = {
            "postfit_member":member, "failed_veto_checks":flags[r],
            "native": {key:meta[key] for key in ("erf_tr","erf_vl","chi2","best_epoch","stop_epoch",
                                                  "pos_state","preprocessing","arc_lengths","integrability")},
            "recomputed_per_point":scores,
            "stop":stop_reason((fit.parent/f"train-{r}.log").read_text(),
                               meta,card["parameters"]),
            "weights_sha256":sha256(weights),"weights_file":weights.name,
            "boundary":boundary, "native_constraint_diagnostics":constraint,
            "off_node_readback":{
                "passes_original_gate": bool(off_node.all()),
                "failures": [{"dataset":str(d),"id":int(n),"evolved_minus_network":float(val)}
                             for d,n,val in zip(inputs["dataset"][~off_node],
                                 inputs["point_id"][~off_node],delta[~off_node],strict=True)],
                "max_abs":float(np.max(abs(delta))),
                "common_covariance_whitened_rms":float(np.sqrt(score(delta,np.zeros_like(delta),
                                                                      full,cov_common))),
                "change_in_real_chi2_per_point_using_grid":
                    score(after,real,full)-scores["chi2"],
            },
        }
        own_pseudo.append(actual); network_pred.append(before); evolved_pred.append(after)
        central_predictions.cache_clear()
        del net
        keras.backend.clear_session()
        gc.collect()
    mean = post_values[1:].mean(axis=0)
    level0["close"](post_values[0],mean,tol,"grid_readback")
    sumrules=API.sum_rules_table(pdf=fit.name, Q=q0)
    sumrules.to_csv(out/"native-sum-rules.csv",sep="\t")
    np.savez_compressed(out/"predictions.npz", dataset=inputs["dataset"], point_id=inputs["point_id"],
        experiment=inputs["experiment"], real=real, cov_fit=cov, cov_common=cov_common,
        t0_fit=inputs["t0_prediction"], t0_common=t0_common, planned_replicas=planned,
        postfit_origins=list(mapping.values()), training_mask=inputs["training_mask"],
        pseudodata=own_pseudo, network=network_pred, evolved=evolved_pred,
        postfit=post_values, postfit_replica_mean=mean)
    summary = {"fit":fit.name, "t0":card["datacuts"]["t0pdfset"], "points":len(real),
               "postfit_mapping":mapping,"planned_members":planned,"members":metrics,
               "common_fixed_central_chi2_per_point":score(post_values[0],real,full,cov_common),
               "common_fixed_replica_mean_chi2_per_point":score(mean,real,full,cov_common),
               "common_fixed_error_members_chi2_per_point":
                   [score(p,real,full,cov_common) for p in post_values[1:]],
               "own_central_chi2_per_point":score(post_values[0],real,full),
               "median_validation_per_point":float(np.median(
                   [m["recomputed_per_point"]["erf_vl"] for m in metrics.values()])),
               "median_training_per_point":float(np.median(
                   [m["recomputed_per_point"]["erf_tr"] for m in metrics.values()])),
               "numerical_status":"passed weight, score, export-node and postfit readback checks",
               "off_node_original_gate_passed":all(m["off_node_readback"]["passes_original_gate"]
                                                   for m in metrics.values())}
    (out/"analysis.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(f"{fit.name}: {len(planned)} readbacks, {len(mapping)} accepted; native scores reproduced")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("fit","preflight","common_preflight","study","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    lhapdf.setVerbosity(0)
    analyse(a.fit,a.preflight,a.common_preflight,json.loads(a.study.read_text()),a.output)


if __name__=="__main__":
    main()
