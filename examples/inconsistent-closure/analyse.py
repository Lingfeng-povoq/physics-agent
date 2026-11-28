"""Reconstruct trained network predictions and verify native L2 and losses."""

import argparse
import gc
import json
from pathlib import Path
import runpy
import sys

import lhapdf
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from validphys.convolution import central_predictions

from error_model import read
from physics_agent.state.records import sha256
from physics_agent.tools.nnpdf import local_api
from physics_agent.tools.pdf_closure import closure_diagnostics


def native_audit_helpers():
    directory = Path(__file__).resolve().parents[1] / "theory-covariance"
    sys.path.insert(0, str(directory))
    try:
        return runpy.run_path(str(directory / "audit.py"))
    finally:
        sys.path.pop(0)


def quadratic(residual, covariance):
    white = solve_triangular(cholesky(covariance, lower=True), residual.T, lower=True)
    return np.sum(white**2, axis=0) / covariance.shape[0]


def postfit_members(fit, planned):
    post = fit / "postfit"
    mapping = sorted((int(p.name.rsplit("_",1)[1]), int(p.resolve().name.rsplit("_",1)[1]))
                     for p in post.glob("replica_*") if p.is_symlink())
    veto = json.loads((post / "veto_count.json").read_text())
    ordered = sorted(planned, key=lambda r: f"replica_{r}")
    selected = [r for r, keep in zip(ordered, veto["Total"], strict=True) if keep]
    if mapping != list(enumerate(selected,1)):
        raise ValueError("Postfit mappings and veto selection disagree")
    flags = {r:[key for key, mask in veto.items() if isinstance(mask,list) and key != "Total"
                and not mask[ordered.index(r)]] for r in planned}
    return mapping, veto, flags


def diagnostics(label, predictions, members, study, parameters, fields, matrices):
    if len(members) < 2:
        return {"status":"fewer than two members", "members":members}
    point_ids = [f"{d}:{int(i)}" for d,i in zip(parameters["dataset"],parameters["point_ids"],strict=True)]
    result = closure_diagnostics(
        predictions, parameters["t0"], parameters["l1"], parameters["covariance_gen"],
        point_ids=point_ids,covariance_ids=point_ids,
        member_ids=members, covariance_label=study["matrix_reference"],
    )
    for entry in ("mean","sample_stddev","sample_covariance","correlation","chi2_members_vs_level1"):
        fields[label+"_"+entry] = getattr(result,entry)
    return {"members":members,"covariance_label":result.covariance_label,
            **{name:float(getattr(result,name)) for name in ("bias","variance","delta_chi2",
                                                          "chi2_mean_vs_level1","chi2_law_vs_level1")},
            "mean_score_on_evaluation_matrices": {
                key: float(quadratic(result.mean - parameters["l1"], cov)) for key,cov in matrices.items()
            }}


def analyse(work, arm, preflight, study, logs, output):
    import keras
    from n3fit.backends import set_initial_state

    helpers = native_audit_helpers()
    level0 = helpers["level0"]
    fit = work / study["names"][arm]
    card = read(fit / "filter.yml")
    api = local_api()
    set_initial_state(debug=card["debug"],max_cores=1,double_precision=False)
    lhapdf.setVerbosity(0)
    datasets = [api.dataset(dataset_input=item,**level0["dataset_args"](card))
                for item in card["dataset_inputs"]]
    legacy = [ds.commondata.legacy_names[0] if ds.commondata.legacy_names else ds.name for ds in datasets]
    with np.load(preflight) as stored:
        fields = dict(stored)
    l1, t0 = fields["l1"], fields["t0"]
    fitting = fields[f"{arm}_fitting"]
    sampling = fields[f"{arm}_sampling"]
    tol = study["tolerances"]
    close = dict(atol=tol["matrix_atol"], rtol=tol["matrix_rtol"])

    with np.load(work/"control-outer.npz") as outer:
        np.testing.assert_array_equal(outer["t0"],t0)
        np.testing.assert_array_equal(outer["l1"],l1)
        np.testing.assert_allclose(outer["covariance"],fields["covariance_gen"],**close)
        fields["covariance_gen"] = outer["covariance"]
    matrices = {"generating":fields["covariance_gen"]}
    for label,name in study["names"].items():
        with np.load(work/name/f"capture-replica-{study['replicas'][0]}"/"fitting.npz") as raw:
            np.testing.assert_allclose(raw["covariance"],fields[f"{label}_fitting"],**close)
            matrices[label] = raw["covariance"]
    group = "HERACOMB"
    axis = [(group,str(d),int(i)) for d,i in zip(fields["dataset"], fields["point_ids"], strict=True)]
    saved_axis, setup = helpers["labelled_matrix"](level0["member_file"](fit/"tables","fitting_covmat_table.csv"))
    if axis != saved_axis:
        raise ValueError("Setup covariance uses a different point order")
    fields["setup_fitting"] = setup

    output.mkdir(parents=True)
    planned = study["replicas"]
    aliases = level0["fit_readbacks"](fit,output,planned)
    mapping, veto, flags = postfit_members(fit,planned)
    grid_pdf = api.pdf(pdf=fit.name)
    released = helpers["convolution"](datasets,grid_pdf,axis,False)
    if grid_pdf.load_t0().central_member.memberID != 0 or len(released) != len(mapping) + 1:
        raise ValueError("Invalid released member mapping")
    readback_tol = dict(grid_readback_abs=tol["grid_atol"],grid_readback_rel=tol["grid_rtol"])
    saved_group_opts = dict(study,same_trvl_per_replica=card["same_trvl_per_replica"],
                            tolerances=dict(matrix_abs=tol["matrix_atol"],matrix_rel=tol["matrix_rtol"]))
    group_capture = fit / f"capture-replica-{planned[0]}"
    with np.load(group_capture/"fitting.npz") as raw:
        actual_fitting = raw["covariance"]
        for field in ("training_precision", "validation_precision", "true_precision"):
            fields[field] = raw[field]
    with np.load(sorted(group_capture.glob("sampling-*.npz"))[0]) as raw:
        actual_sampling = raw["covariance"]
    fields["actual_fitting"], fields["actual_sampling"] = actual_fitting, actual_sampling
    np.testing.assert_allclose(actual_fitting,fitting,**close)
    np.testing.assert_allclose(actual_sampling,sampling,**close)
    fitting = actual_fitting

    q0 = float(datasets[0].thspec.get_description()["Q0"])
    networks, grids, pseudodata, masks, seeds, native_losses = [], [], [], [], [], []
    metrics = {}
    for replica in planned:
        rep = fit/"nnfit"/f"replica_{replica}"
        meta = json.loads((rep/f"{fit.name}.json").read_text())
        weights = rep/card["save"]
        actual, train, seed, calls, found_group = helpers["saved_group"](fit, replica, axis, legacy,
                                                                         saved_group_opts,l1,fitting)
        if found_group != group:
            raise ValueError("Unexpected native error grouping")
        helpers["saved_pseudo"](rep,axis,replica,actual,train)
        net = level0["load_network"](card,q0,replica,weights)
        before = helpers["convolution"](datasets,net,axis,True)
        after = helpers["convolution"](datasets,api.pdf(pdf=aliases[replica]),axis,True)
        member = next((m for m,r in mapping if r == replica),None)
        if member is not None:
            np.testing.assert_allclose(released[member],after,rtol=2e-14,atol=2e-14)
        boundary = level0["check_boundary"](fit,net,lhapdf.mkPDF(aliases[replica],0),q0,readback_tol,replica)
        values = [
            quadratic((before-actual)[train],fitting[np.ix_(train,train)]),
            quadratic((before-actual)[~train],fitting[np.ix_(~train,~train)]),
            quadratic(before-l1,fitting),
        ]
        native = [meta[k] for k in ("erf_tr","erf_vl","chi2")]
        np.testing.assert_allclose(values,native,atol=tol["loss_atol"],rtol=tol["loss_rtol"])
        delta = after-before
        bad = ~np.isclose(after,before,atol=tol["grid_atol"],rtol=tol["grid_rtol"])
        log = (logs / f"{arm}-train-{replica:02d}.log").read_text()
        stop = "nonfinite optimization loss" if "NaN found" in log else (
            "epoch budget" if meta["stop_epoch"] >= card["parameters"]["epochs"] else "native early stopping"
        )
        metrics[replica] = {
            "native":meta,"stop":stop,"postfit_member":member,"vetoes":flags[replica],
            "weights_sha256":sha256(weights),"boundary":boundary,"sampling_calls":calls,
            "scores":dict(zip(("training_L2","validation_L2","all_L1"),map(float,values),strict=True)),
            "off_node_points_outside_original_tolerance":int(bad.sum()),
            "off_node_max_abs":float(np.max(np.abs(delta))),
            "off_node_common_whitened_rms": float(np.sqrt(quadratic(delta,matrices["generating"]))),
        }
        networks.append(before)
        grids.append(after)
        pseudodata.append(actual)
        masks.append(train)
        seeds.append(seed)
        native_losses.append(native)
        central_predictions.cache_clear()
        keras.backend.clear_session()
        del net
        gc.collect()
        print(f"{arm} replica {replica}: saved weights, recorded split and native chi2 agree",flush=True)

    level0["close"](released[0],released[1:].mean(axis=0),readback_tol,"grid_readback")
    networks = np.stack(networks)
    fields.update({
        "replicas":planned,"postfit_origins":[r for _,r in mapping],"network":networks,"evolved":grids,
        "released":released,"pseudodata":pseudodata,"masks":masks,"group_seeds":seeds,"native_losses":native_losses,
    })
    np.savez_compressed(output/"weight-check.npz",**fields)
    (output/"member-checks.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n")
    accepted = fields["postfit_origins"]
    summary = {"arm":arm,"group":group,"legacy_names":legacy,"postfit_mapping":mapping,
               "veto":veto,"members":metrics,"scores":{
                   "all":diagnostics("all",networks,planned,study,fields,fields,matrices),
                   "postfit":diagnostics("postfit",networks[[planned.index(i) for i in accepted]],
                                         accepted,study,fields,fields,matrices),
               },"setup_max_difference_vs_fit":float(np.max(np.abs(setup-actual_fitting))),
               "released_member0_vs_evolved_replica_mean_max_abs":
                   float(np.max(np.abs(released[0]-released[1:].mean(axis=0))))}
    np.savez_compressed(output/"arrays.npz",**fields)
    (output/"analysis.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=("control","underestimated"))
    for name in ("work","preflight","study","logs","output"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    analyse(args.work,args.arm,args.preflight,json.loads(args.study.read_text()),args.logs,args.output)
