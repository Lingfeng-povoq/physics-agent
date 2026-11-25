#!/usr/bin/env python
"""Check the fixed HERA Level-0 case from native weights, grids and covariance."""

import argparse
import json
from pathlib import Path

import lhapdf
import numpy as np
import pandas as pd
from ruamel.yaml import YAML
from validphys.api import API
from validphys.calcutils import calc_chi2
from validphys.convolution import central_predictions, predictions
from validphys.n3fit_data import replica_nnseed, replica_trvlseed

from physics_agent.state.records import sha256, write_json


def yaml(path):
    return YAML(typ="safe").load(path)


def tsv(path):
    return pd.read_csv(path, sep="\t", float_precision="round_trip")


def member_file(repdir, ending):
    paths = list(repdir.glob("*" + ending))
    if len(paths) != 1:
        raise ValueError(f"expected one {ending} in {repdir}")
    return paths[0]


def close(observed, expected, limits, name):
    np.testing.assert_allclose(observed, expected, atol=limits[name + "_abs"],
                               rtol=limits[name + "_rel"], err_msg=name)


def dataset_args(card):
    cuts = {key: card["datacuts"][key] for key in ("q2min", "w2min")}
    return dict(theoryid=card["theory"]["theoryid"], use_cuts="internal",
                filter_defaults=cuts, added_filter_rules=card.get("added_filter_rules", []))


def data_inputs(fit, card, study):
    dsname = study["dataset"]
    limits = study["tolerances"]
    args = dataset_args(card)
    ds = API.dataset(dataset_input=card["dataset_inputs"][0], **args)
    law = API.pdf(pdf=study["law_pdf"])
    member = law.load_t0().central_member
    if member.memberID != study["law_member"] or ds.name != dsname:
        raise ValueError("data or central member differs from study definition")
    ids = np.loadtxt(fit / "filter" / dsname / f"FKMASK_{dsname}.dat", dtype=int, ndmin=1)
    native_y = yaml(fit / "filter" / dsname / f"filtered_data_{dsname}.yaml")["data_central"]
    native_y = np.asarray(native_y)
    assert len(ids) == study["selected_points_expected"] and len(set(ids)) == len(ids)
    law_y = central_predictions(ds, law)
    np.testing.assert_array_equal(law_y.index, ids)
    np.testing.assert_array_equal(law_y.columns, [study["law_member"]])
    law_y = law_y[0].to_numpy()
    np.testing.assert_allclose(native_y, law_y, atol=limits["pseudodata_atol"],
                               rtol=limits["pseudodata_rtol"])

    covariance_file = member_file(fit / "tables", "fitting_covmat_table.csv")
    covariance_table = pd.read_csv(covariance_file, sep="\t", header=[0, 1, 2],
                                   index_col=[0, 1, 2], float_precision="round_trip")
    assert all(left == (right[0], right[1], int(right[2]))
               for left, right in zip(covariance_table.index, covariance_table.columns, strict=True))
    np.testing.assert_array_equal(covariance_table.index.get_level_values(2), ids)
    covariance = covariance_table.to_numpy()
    np.testing.assert_allclose(covariance, covariance.T, atol=1e-16)
    np.linalg.cholesky(covariance)
    native_covariance = API.dataset_inputs_t0_exp_covmat(
        dataset_inputs=card["dataset_inputs"], t0pdfset=card["datacuts"]["t0pdfset"],
        t0theoryid=card["theory"]["t0theoryid"], use_t0=True, **args)
    np.testing.assert_allclose(covariance, native_covariance, atol=1e-15, rtol=1e-11)
    return ds, law, ids, native_y, law_y, covariance, {
        "max_abs_pseudodata_minus_law": float(np.max(np.abs(native_y - law_y))),
        "max_abs_covariance_minus_validphys_t0": float(np.max(np.abs(covariance-native_covariance))),
        "covariance_min_eigenvalue": float(np.linalg.eigvalsh(covariance)[0]),
        "actual_data_points": ds.commondata.ndata,
    }


def seed_info(card, replica):
    return {"nnseed": replica_nnseed(replica, card["nnseed"]),
            "trvlseed": replica_trvlseed(replica, card["trvlseed"], card["same_trvl_per_replica"])}


def load_network(card, q0, replica, weights):
    from n3fit.model_gen import ReplicaSettings, generate_pdf_model
    from n3fit.vpinterface import N3PDF

    params, fit = card["parameters"], card["fitting"]
    settings = ReplicaSettings(
        seed=seed_info(card, replica)["nnseed"], nodes=params["nodes_per_layer"],
        activations=params["activation_per_layer"], initializer=params["initializer"],
        architecture=params["layer_type"], dropout_rate=params["dropout"],
    )
    model = generate_pdf_model([settings], flav_info=fit["basis"], fitbasis=fit["fitbasis"],
                               impose_sumrule=card.get("sum_rules", True)).split_replicas()[0]
    model.load_weights(weights)
    return N3PDF(model, fit_basis=fit["basis"], name=f"trained-network-{replica}", Q=q0)


def penalty_results(card, model, best_epoch):
    from n3fit.layers.losses import LossIntegrability, LossPositivity
    from n3fit.model_trainer import (PUSH_INTEGRABILITY_EACH, PUSH_POSITIVITY_EACH,
                                     _LM_initial_and_multiplier)

    params = card["parameters"]
    args = dataset_args(card)
    pos = API.posdatasets(positivity=card["positivity"], **args)
    integ = API.integdatasets(integrability=card["integrability"], **args)
    records = []
    for kind, sets, loss_type, cfg, step in (
        ("positivity", pos, LossPositivity, params["positivity"], PUSH_POSITIVITY_EACH),
        ("integrability", integ, LossIntegrability, params.get("integrability", {}), PUSH_INTEGRABILITY_EACH),
    ):
        for spec in sets:
            pred = central_predictions(spec, model).to_numpy().reshape(1, 1, -1)
            initial, multiplier = _LM_initial_and_multiplier(
                cfg.get("initial"), cfg.get("multiplier"), spec.maxlambda, params["epochs"] // step)
            # Native callback multiplies after each 100th update. Best epochs are zero-based.
            coeff = initial * multiplier ** (int(best_epoch) // step)
            value = loss_type(c=coeff)(pred)
            records.append({"kind": kind, "dataset": spec.name, "points": pred.size,
                            "lambda_at_best_epoch_before_callback": coeff,
                            "unnormalized_loss": float(np.asarray(value).item()),
                            "negative_predictions": int((pred < 0).sum()),
                            "smallest_prediction": float(pred.min())})
    return records


def split_axis(repdir, replica, ids, native_y):
    axes = {}
    for name, suffix in (("all", "pseudodata_table.csv"), ("train", "training_pseudodata.csv"),
                         ("validation", "validation_pseudodata.csv")):
        table = tsv(member_file(repdir, suffix))
        part = table["id"].to_numpy()
        assert len(set(part)) == len(part) and set(part) <= set(ids)
        picked = np.flatnonzero(np.isin(ids, part))
        np.testing.assert_array_equal(ids[picked], part)
        np.testing.assert_allclose(native_y[picked], table[f"replica {replica}"], atol=2e-15, rtol=2e-15)
        axes[name] = picked
    np.testing.assert_array_equal(ids[axes["all"]], ids)
    np.testing.assert_array_equal(np.sort(np.concatenate([axes["train"], axes["validation"]])),
                                  axes["all"])
    return axes


def chi2_values(pred, targets, covariance, indices):
    c = covariance[np.ix_(indices, indices)]
    delta = pred[indices] - targets[indices]
    total = float(delta @ np.linalg.solve(c, delta))
    native = float(calc_chi2(np.linalg.cholesky(c), delta))
    np.testing.assert_allclose(total, native, atol=1e-12, rtol=1e-11)
    return {"points": len(indices), "chi2": total, "chi2_per_point": total / len(indices),
            "validphys_chi2": native}


def fit_readbacks(fit, output, replicas):
    """Use independent LHAPDF names for every evolved file, including native vetoes."""
    native_name = fit.name
    native_info = (fit / "nnfit" / f"{native_name}.info").read_text()
    grids = output / "preselection_lhapdf"
    grids.mkdir()
    lhapdf.pathsPrepend(str(grids))
    for replica in replicas:
        name = f"{native_name}_diagnostic_{replica}"
        folder = grids / name
        folder.mkdir()
        (folder / f"{name}.info").write_text(native_info.replace("REPLACE_NREP", "1"))
        (folder / f"{name}_0000.dat").symlink_to(
            fit / "nnfit" / f"replica_{replica}" / f"{native_name}.dat")
    return {replica: f"{native_name}_diagnostic_{replica}" for replica in replicas}


def check_boundary(fit, network, pdf, q0, limits, replica):
    from evolven3fit.evolve import ExportGrid

    filename = fit / "nnfit" / f"replica_{replica}" / f"{fit.name}.exportgrid"
    saved = ExportGrid(**yaml(filename))
    if saved.replica != replica or not np.isclose(saved.q20, q0*q0, rtol=0, atol=2e-14):
        raise ValueError("fit boundary Q0 or member mismatch")
    pids = [int(pid) for pid in saved.pids if int(pid) in pdf.flavors()]
    cols = [saved.pids.index(pid) for pid in pids]
    reconstructed = network.load_t0().grid_values(pids, saved.xgrid, [q0])[0, :, :, 0].T
    close(reconstructed, saved.pdfgrid[:, cols], limits, "grid_readback")
    readback = np.array([[pdf.xfxQ(pid, float(x), q0) for pid in pids] for x in saved.xgrid])
    close(readback, saved.pdfgrid[:, cols], limits, "grid_readback")
    return {"q0": q0, "points": len(saved.xgrid), "pids": pids, "original_replica": replica,
            "native_exportgrid_sha256": sha256(filename),
            "max_abs_lhapdf_minus_exportgrid": float(np.max(np.abs(readback-saved.pdfgrid[:, cols]))),
            "max_abs_restored_model_minus_exportgrid": float(np.max(np.abs(reconstructed-saved.pdfgrid[:, cols])))}


def plot_results(table, curves, output):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 1, figsize=(8.0, 6.3), sharex=True, layout="constrained")
    x = table["id"]
    ax[0].plot(x, table["pseudodata"], color="black", lw=0.8, label="Level-0 nominal")
    for c in table.columns:
        if c.startswith("evolved_") and c != "evolved_central":
            label = f"Replica {c.split('_')[-1]}"
            ax[0].scatter(x, table[c], s=7, label=label)
            ax[1].plot(x, (table[c] - table["pseudodata"]) / table["sigma_t0"], lw=0.85, label=label)
    ax[0].set(ylabel="Reduced cross section")
    ax[1].set(xlabel="Original point ID (zero-based)", ylabel=r"Residual / $\sqrt{C_{ii}}$")
    ax[1].axhline(0, color="black", lw=0.7)
    ax[0].legend()
    for axis in ax:
        axis.grid(alpha=.15)
    fig.savefig(output / "closure-observables.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(8, 5.9), layout="constrained")
    for ax, (label, group) in zip(axes.flat, curves.groupby("combination", sort=False), strict=True):
        ax.plot(group.x, group.law, color="black", label="Generating PDF")
        for col in group.filter(regex=r"^replica_").columns:
            ax.plot(group.x, group[col], lw=0.85, label=col.replace("_", " ").capitalize())
        ax.set(xscale="log", xlabel="x", ylabel=label)
        ax.grid(alpha=.15)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(f"PDFs at Q = {curves.Q_GeV.iloc[0]:g} GeV")
    fig.savefig(output / "closure-pdfs.pdf")
    plt.close(fig)


def analyse(fit, study, output):
    from n3fit.backends import set_initial_state

    card = yaml(fit / "filter.yml")
    set_initial_state(debug=card.get("debug", False), max_cores=1, double_precision=False)
    ds, law, ids, targets, reference, covariance, audits = data_inputs(fit, card, study)
    limits = study["tolerances"]
    q0 = float(ds.thspec.get_description()["Q0"])
    output.mkdir()
    np.save(output / "covariance.npy", covariance)
    np.save(output / "covariance-axis.npy", ids)
    kin = ds.commondata.load().kinematics.iloc[ids].to_numpy()
    table = pd.DataFrame({"id": ids, "x": kin[:, 0], "Q2_GeV2": kin[:, 1], "y": kin[:, 2],
                          "pseudodata": targets, "validphys_law": reference,
                          "sigma_t0": np.sqrt(covariance.diagonal())})
    table["published_data"] = ds.load_commondata().central_values.to_numpy()
    diagnostics = fit_readbacks(fit, output, study["replicas"])
    post = fit / "postfit"
    pass_map = {int(p.name.split("_")[-1]): int(p.resolve().name.split("_")[-1])
                for p in post.glob("replica_*") if p.is_symlink()}
    if not pass_map:
        raise ValueError("expected at least one native postfit selection")
    if len(set(pass_map.values())) != len(pass_map) or not set(pass_map.values()) <= set(study["replicas"]):
        raise ValueError("invalid native postfit mapping")
    lhapdf.pathsPrepend(str(post))
    post_pdf = API.pdf(pdf=fit.name)
    assert post_pdf.get_members() == len(pass_map) + 1
    post_pred = predictions(ds, post_pdf)
    np.testing.assert_array_equal(post_pred.index, ids)
    table["evolved_central"] = post_pred[0].to_numpy()
    members = {}
    pdfs = {}
    for replica, name in diagnostics.items():
        repdir = fit / "nnfit" / f"replica_{replica}"
        info = json.loads((repdir / f"{fit.name}.json").read_text())
        axes = split_axis(repdir, replica, ids, targets)
        table[f"split_{replica}"] = np.where(np.isin(np.arange(len(ids)), axes["train"]),
                                             "train", "validation")
        network = load_network(card, q0, replica, repdir / card["save"])
        before = central_predictions(ds, network)
        after = central_predictions(ds, API.pdf(pdf=name))
        np.testing.assert_array_equal(before.index, ids)
        np.testing.assert_array_equal(after.index, ids)
        before, after = before[0].to_numpy(), after[0].to_numpy()
        table[f"network_{replica}"] = before
        table[f"evolved_{replica}"] = after
        close(after, before, limits, "grid_readback")
        pdfs[replica] = lhapdf.mkPDF(name, 0)
        boundary = check_boundary(fit, network, pdfs[replica], q0, limits, replica)
        selected = next((idx for idx, original in pass_map.items() if original == replica), None)
        if selected is not None:
            close(post_pred[selected].to_numpy(), after, limits, "grid_readback")
        scores = {}
        for split, index in axes.items():
            scores[split] = {"network": chi2_values(before, targets, covariance, index),
                             "evolved": chi2_values(after, targets, covariance, index)}
            key = {"train": "erf_tr", "validation": "erf_vl", "all": "chi2"}[split]
            scores[split]["native_n3fit_chi2_per_point"] = info[key]
            close(scores[split]["network"]["chi2_per_point"], info[key], limits, "native_chi2")
        recovery = all(item["evolved"]["chi2_per_point"] <= limits["fit_chi2_per_point_max"]
                       for item in scores.values())
        members[replica] = {"selected_member": selected, "scores": scores, "recovery_passed": recovery,
                            "seeds": seed_info(card, replica), "stop_epoch": info["stop_epoch"],
                            "best_epoch_zero_based": info["best_epoch"], "pos_state": info["pos_state"],
                            "max_abs_export_prediction_delta": float(np.max(np.abs(after-before))),
                            "boundary_readback": boundary, "constraint_losses_at_best_weights":
                                penalty_results(card, network, info["best_epoch"])}
    mean = table[[f"evolved_{original}" for original in pass_map.values()]].mean(axis=1)
    close(mean, table["evolved_central"], limits, "grid_readback")
    if not table["split_1"].equals(table["split_2"]):
        raise ValueError("the frozen common split changed")
    caxes = split_axis(fit / "nnfit/replica_1", 1, ids, targets)
    central_scores = {split: chi2_values(table["evolved_central"].to_numpy(), targets, covariance, index)
                      for split, index in caxes.items()}
    table.to_csv(output / "predictions.csv", index=False, float_format="%.17g")
    q = 10.0
    x = np.geomspace(float(table.x.min()), float(table.x.max()), 120)
    combinations = {"xΣ (u, d, s, c)": {-4:1,-3:1,-2:1,-1:1,1:1,2:1,3:1,4:1},
                    "xg": {21:1}, "x(s+s̄)": {3:1,-3:1}, "x(c+c̄)": {4:1,-4:1}}
    law_pdf = law.load_t0().central_member
    curves = []
    for label, coeffs in combinations.items():
        def evaluate(pdf):
            return [sum(weight * pdf.xfxQ(pid, float(xx), q) for pid, weight in coeffs.items()) for xx in x]
        curves.append(pd.DataFrame({"combination": label, "x": x, "Q_GeV": q,
                                    "law": evaluate(law_pdf),
                                    **{f"replica_{replica}": evaluate(pdf) for replica, pdf in pdfs.items()}}))
    curves = pd.concat(curves, ignore_index=True)
    curves.to_csv(output / "pdf-curves.csv", index=False, float_format="%.17g")
    plot_results(table, curves, output)
    write_json(output / "metrics.json", {"status": "validated_numerics", "postfit_mapping": pass_map,
               "science_passed": all(members[i]["recovery_passed"] for i in pass_map.values()),
               "prepare": audits, "members": members, "postfit_central": central_scores,
               "x_range": [float(table.x.min()), float(table.x.max())],
               "q2_range": [float(table.Q2_GeV2.min()), float(table.Q2_GeV2.max())]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    study = json.loads(args.study.read_text())
    if args.prepare_only:
        card = yaml(args.fit / "filter.yml")
        *_, audits = data_inputs(args.fit, card, study)
        write_json(args.output, {"checks": audits,
                   "effective_seeds": {i: seed_info(card, i) for i in study["replicas"]}})
    else:
        analyse(args.fit.resolve(), study, args.output.resolve())


if __name__ == "__main__":
    main()
