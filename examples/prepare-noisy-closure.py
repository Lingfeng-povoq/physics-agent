#!/usr/bin/env python
"""Audit native Level-1 and Level-2 sampler inputs before starting any training."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from ruamel.yaml import YAML
from validphys.api import API
from validphys.convolution import central_predictions
from validphys.covmats import dataset_inputs_covmat_from_systematics
from validphys.n3fit_data import group_replica_mcseed, replica_mcseed, replica_nnseed, replica_trvlseed
from validphys.pseudodata import group_multiplicative_errors, group_positivity_mask

from physics_agent.state.records import write_json


def yaml(path):
    return YAML(typ="safe").load(path)


def covariance_table(fit, ids):
    path, = (fit / "tables").glob("*fitting_covmat_table.csv")
    frame = pd.read_csv(path, sep="\t", header=[0, 1, 2], index_col=[0, 1, 2])
    axes = [tuple((a, b, int(c)) for a, b, c in axis) for axis in (frame.index, frame.columns)]
    assert axes[0] == axes[1]
    np.testing.assert_array_equal([p[2] for p in axes[0]], ids)
    return frame.to_numpy()


def draw(mean, cov, seed):
    """Independent arithmetic for this case's untruncated, additive draw."""
    return mean + np.linalg.cholesky(cov) @ np.random.default_rng(seed).normal(size=len(mean))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level1", type=Path)
    parser.add_argument("level2", type=Path)
    parser.add_argument("level0_evidence", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    study = json.loads(args.study.read_text())
    limits = study["tolerances"]
    frozen = args.level0_evidence
    first, second = args.level1.resolve(), args.level2.resolve()
    card1, card = [yaml(fit / "filter.yml") for fit in (first, second)]
    assert not card1["genrep"] and card["genrep"]
    assert card["closuretest"] == card1["closuretest"]
    seeds = study["seeds"]
    assert card["closuretest"]["filterseed"] == seeds["filter"]
    assert card["mcseed"] == seeds["mc"] and card["nnseed"] == seeds["nn"] and card["trvlseed"] == seeds["trvl"]
    for config in (card1, card):
        assert config["use_t0_sampling"] and not config["separate_multiplicative"]
        assert not config["resample_negative_pseudodata"] and not config["diagonal_basis"]
        assert config["same_trvl_per_replica"] and not config.get("theorycovmatconfig")
        assert config["theory"]["theoryid"] == config["closuretest"]["faketheoryid"] == config["theory"]["t0theoryid"]
        assert config["closuretest"]["fakepdf"] == config["datacuts"]["t0pdfset"] == study["law_pdf"]
        assert config["closuretest"]["fakedata"] and config["closuretest"]["fakenoise"]
    common = dict(dataset_inputs=card["dataset_inputs"], theoryid=study["theory_id"], use_cuts="internal",
                  filter_defaults={k: card["datacuts"][k] for k in ("q2min", "w2min")},
                  added_filter_rules=card["added_filter_rules"], diagonal_basis=False)
    law = API.pdf(pdf=study["law_pdf"])
    assert int(law.load_t0().central_member.memberID) == study["law_member"]
    original = API.data(**common)
    dataset, = original.datasets
    ids = np.asarray(dataset.cuts.load())
    assert len(ids) == study["selected_points_expected"]
    np.testing.assert_array_equal(ids, np.load(frozen / "covariance-axis.npy", allow_pickle=False))
    frame = central_predictions(dataset, law)
    np.testing.assert_array_equal(frame.index, ids)
    tstar = frame[study["law_member"]].to_numpy()
    base = pd.read_csv(frozen / "predictions.csv")
    np.testing.assert_array_equal(base["id"], ids)
    np.testing.assert_allclose(base["pseudodata"], tstar, rtol=limits["pseudodata_rtol"],
                               atol=limits["pseudodata_atol"])
    level0_cd = API.level0_commondata_wc(fakepdf=study["law_pdf"], **common)
    np.testing.assert_array_equal(level0_cd[0].central_values, tstar)
    c1 = dataset_inputs_covmat_from_systematics(level0_cd, original.dsinputs,
                                                use_weights_in_covmat=False, norm_threshold=None)
    for cov in (c1,):
        np.testing.assert_allclose(cov, cov.T, atol=limits["covariance_abs"], rtol=limits["covariance_rel"])
        np.linalg.cholesky(cov)
    d1 = draw(tstar, c1, seeds["filter"])
    native_d1 = API.make_level1_data(fakepdf=study["law_pdf"], filterseed=seeds["filter"], **common)
    d1_native = native_d1[0].central_values.to_numpy()
    np.testing.assert_allclose(d1, d1_native, atol=2e-14, rtol=2e-14)
    for fit in (first, second):
        path = fit / "filter" / dataset.name
        np.testing.assert_array_equal(np.loadtxt(path / f"FKMASK_{dataset.name}.dat", dtype=int), ids)
        from_disk = yaml(path / f"filtered_data_{dataset.name}.yaml")["data_central"]
        np.testing.assert_array_equal(d1_native, from_disk)
    filtered = dict(**common, fit=second.name, use_fitcommondata=True,
                    t0pdfset=study["law_pdf"], t0theoryid=study["theory_id"], use_t0=True,
                    use_t0_sampling=True)
    loaded = API.data(**filtered).load_commondata()
    np.testing.assert_array_equal(loaded[0].central_values, d1_native)
    assert group_multiplicative_errors(loaded, sep_mult=False) is None
    assert group_positivity_mask(loaded, resample_negative_pseudodata=False) is None
    c2 = API.dataset_inputs_sampling_covmat(**filtered)
    cfit = API.dataset_inputs_fitting_covmat(**filtered)
    covariance_setup = [covariance_table(fit, ids) for fit in (first, second)]
    old_cov = np.load(frozen / "covariance.npy", allow_pickle=False)
    for cov in (c2, cfit, *covariance_setup):
        np.testing.assert_allclose(cov, c1, atol=limits["covariance_abs"], rtol=limits["covariance_rel"])
        np.testing.assert_allclose(cov, old_cov, atol=limits["covariance_abs"], rtol=limits["covariance_rel"])
    samples, effective = [], {}
    for replica in study["replicas"]:
        trvl = int(replica_trvlseed(replica, card["trvlseed"], True))
        nn = int(replica_nnseed(replica, card["nnseed"]))
        mc = int(replica_mcseed(replica, card["mcseed"], True))
        group_mc = int(group_replica_mcseed(mc, loaded))
        settings = dict(replica=replica, trvlseed=card["trvlseed"], same_trvl_per_replica=True,
                        mcseed=card["mcseed"], genrep=True, **filtered)
        values = API.make_replica(**settings)
        np.testing.assert_allclose(draw(d1_native, c2, group_mc), values, atol=2e-14, rtol=2e-14)
        tr, vl = API.replica_mask(**settings)
        np.testing.assert_array_equal(tr.index.get_level_values("id"), ids)
        training = base["split_1"].to_numpy() == "train"
        np.testing.assert_array_equal(tr.to_numpy().ravel(), training)
        np.testing.assert_array_equal(vl.to_numpy().ravel(), ~training)
        group = str(tr.index.get_level_values("group")[0])
        salted_split = trvl + int(hashlib.sha256(group.encode()).hexdigest(), 16) % 10**8
        effective[replica] = {"nnseed": nn, "replica_mcseed": mc, "group_mcseed": group_mc,
                              "replica_trvlseed": trvl, "group_trvlseed": salted_split}
        samples.append(values)
    assert len({sample.tobytes() for sample in samples}) == len(samples)
    out = args.output
    out.mkdir()
    kinematics = base[["id", "x", "Q2_GeV2", "y"]]
    kinematics.to_csv(out / "points.csv", index=False)
    np.savez(out / "pseudodata.npz", points=ids, members=np.asarray(study["replicas"]),
             tstar=tstar, d1=d1_native, d2=np.stack(samples), training=training,
             C1=c1, C2=c2, Cfit=cfit, Csetup1=covariance_setup[0], Csetup2=covariance_setup[1])
    write_json(out / "prepare.json", {
        "effective_seeds_level2": effective,
        "effective_seeds_level1": {i: dict(effective[i], replica_mcseed=None, group_mcseed=None)
                                   for i in (1, 2)},
        "level1_filterseed_direct": seeds["filter"], "group": group,
        "covariance_max_abs_vs_C1": {name: float(np.max(np.abs(c - c1))) for name, c in
                                      zip(("C2", "Cfit", "Csetup1", "Csetup2"),
                                          (c2, cfit, *covariance_setup), strict=True)},
        "min_accepted_values": {"d1": float(d1_native.min()), "d2": float(np.min(samples))},
        "negative_counts": {"d1": int((d1_native < 0).sum()), "d2": int((np.array(samples) < 0).sum())},
        "native_independent_draw_d1_max_abs": float(np.max(np.abs(d1_native-d1))),
        "native_independent_draw_d2_max_abs": max(float(np.max(np.abs(row-draw(d1_native,c2,seed["group_mcseed"]))))
                                                   for row,seed in zip(samples,effective.values(),strict=True)),
        "resampling": False, "separate_multiplicative": False, "use_t0_sampling": True,
    })


if __name__ == "__main__":
    main()
