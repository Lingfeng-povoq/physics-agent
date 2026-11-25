#!/usr/bin/env python
"""Replay both closure levels using only NumPy and archived arrays and states."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=1e-10)


def oracle(covariance):
    eig, axes = np.linalg.eigh(covariance)
    if not np.isfinite(eig).all() or np.min(eig) <= 0:
        raise ValueError("reference covariance must be positive definite")
    transform = axes / np.sqrt(eig)

    def chi2(values):
        return np.sum((np.asarray(values) @ transform)**2, axis=-1)

    return chi2


def replay_preparation(prep, cfg, previous):
    arrays = np.load(prep / "pseudodata.npz", allow_pickle=False)
    audit = json.loads((prep / "prepare.json").read_text())
    points, members = arrays["points"], arrays["members"]
    assert len(set(points)) == len(points) == cfg["selected_points_expected"]
    assert arrays["training"].dtype == bool
    np.testing.assert_array_equal(points, np.load(previous / "covariance-axis.npy", allow_pickle=False))
    np.testing.assert_array_equal(points, np.genfromtxt(previous/"predictions.csv", delimiter=",",
                                                       names=True, dtype=None, encoding="utf-8")["id"])
    prev_split = np.genfromtxt(previous/"predictions.csv", delimiter=",", names=True,
                              dtype=None, encoding="utf-8")["split_1"] == "train"
    np.testing.assert_array_equal(arrays["training"], prev_split)
    np.testing.assert_array_equal(members, cfg["replicas"])
    cov = arrays["Cfit"]
    for key in ("C1","C2","Cfit","Csetup1","Csetup2"):
        np.testing.assert_allclose(arrays[key], cov, atol=cfg["tolerances"]["covariance_abs"],
                                   rtol=cfg["tolerances"]["covariance_rel"])
    tstar, d1, d2 = (arrays[key] for key in ("tstar","d1","d2"))
    source = np.genfromtxt(previous/"predictions.csv", delimiter=",", names=True,
                           dtype=None, encoding="utf-8")
    close(tstar, source["pseudodata"])
    def replay(mean, c, seed):
        return mean + np.random.default_rng(seed).standard_normal(len(mean)) @ np.linalg.cholesky(c).T
    close(d1, replay(tstar, arrays["C1"], cfg["seeds"]["filter"]))
    native_seeds = audit["effective_seeds_level2"]
    nn = np.random.RandomState(cfg["seeds"]["nn"]).randint(0, 2**31, len(members))
    mc = np.random.RandomState(cfg["seeds"]["mc"]).randint(0, 2**31, len(members))
    tr_seed = np.random.RandomState(cfg["seeds"]["trvl"]).randint(0, 2**31)
    salt = int(sha256(audit["group"].encode()).hexdigest(), 16) % 10**8
    tr_mask = np.arange(len(points)) < np.count_nonzero(prev_split)
    np.random.default_rng(tr_seed+salt).shuffle(tr_mask)
    np.testing.assert_array_equal(tr_mask, arrays["training"])
    metadata = previous / "commondata-metadata.yaml"
    resource = json.loads((previous / "native-resources.json").read_text())
    original_metadata, = [i for i in resource["commondata"] if Path(i["path"]).name == "metadata.yaml"]
    assert sha256(metadata.read_bytes()).hexdigest() == original_metadata["sha256"]
    metadata_lines = metadata.read_text().splitlines()
    start = metadata_lines.index("- observable_name: " + cfg["dataset"].rsplit("_",1)[1])
    end = next((i for i in range(start+1,len(metadata_lines)) if metadata_lines[i].startswith("- observable_name: ")),
               len(metadata_lines))
    line, = [line for line in metadata_lines[start:end] if line.startswith("  ported_from: ")]
    legacy_name = line.removeprefix("  ported_from: ")
    mc_salt = int(sha256(legacy_name.encode()).hexdigest(),16) % 10**8
    for i, r in enumerate(members):
        seed = native_seeds[str(r)]
        assert seed["group_mcseed"] == seed["replica_mcseed"]+mc_salt
        assert seed["nnseed"] == nn[i] and seed["replica_mcseed"] == mc[i]
        assert seed["replica_trvlseed"] == tr_seed and seed["group_trvlseed"] == tr_seed+salt
        close(d2[i], replay(d1, arrays["C2"], seed["group_mcseed"]))
    assert len({row.tobytes() for row in d2}) == len(members)
    return arrays


def replay_fit(output, cfg, d):
    raw = np.load(output / "predictions.npz", allow_pickle=False)
    summary = json.loads((output / "metrics.json").read_text())
    np.testing.assert_array_equal(raw["points"],d["points"])
    np.testing.assert_array_equal(raw["planned_members"],cfg["replicas"])
    actual, final = raw["train_members"], raw["selected_members"]
    assert tuple(actual) == tuple(summary["trained"])
    assert set(raw["planned_members"]) == set(actual) | set(summary["failed_training"])
    assert tuple(final) == tuple(summary["postfit_mapping"].values())
    assert set(actual) == set(final) | set(summary["vetoed"])
    assert len(final) >= cfg["minimum_science_members"] or not summary["minimum_statistics_members_met"]
    data = {int(r): d["d2"][i] for i,r in enumerate(d["members"])}
    d1,tstar,cov,tr,N = d["d1"],d["tstar"],d["Cfit"],d["training"],len(d["points"])
    limits = cfg["tolerances"]
    before, evolved = raw["predictions_network"],raw["predictions_evolved"]
    np.testing.assert_allclose(evolved,before,atol=limits["grid_readback_abs"],rtol=limits["grid_readback_rel"])
    worst = 0.
    for key,sel in (("train",tr),("validation",~tr),("all",np.ones(N,dtype=bool))):
        q = oracle(cov[np.ix_(sel,sel)])
        n = sel.sum()
        for i,r in enumerate(actual):
            own = data[r] if cfg["level"]==2 else d1
            close(own,raw["actual_pseudodata"][i])
            row = summary["members"][str(r)]["scores"][key]
            for pred,kind in ((before[i],"network"),(evolved[i],"evolved")):
                for label, y in (("own",own),("d1",d1)):
                    chi = q(pred[sel]-y[sel])
                    close([chi,chi/n],[row[kind][label]["chi2"],row[kind][label]["chi2_per_point"]])
            native = row["native"]
            target = d1 if key == "all" else own
            assert native["target"] == ("d1" if key=="all" else "own")
            value = q(before[i,sel]-target[sel])/n
            np.testing.assert_allclose(value,native["chi2_per_point"],atol=limits["native_chi2_abs"],
                                       rtol=limits["native_chi2_rel"])
            worst = max(worst, abs(value-native["chi2_per_point"]))
    pred = raw["selected_predictions"]
    x = [np.where(actual==r)[0].item() for r in final]
    close(pred, evolved[x])
    mean = pred.mean(axis=0)
    np.testing.assert_allclose(mean,raw["postfit_central"],atol=limits["grid_readback_abs"],
                              rtol=limits["grid_readback_rel"])
    for label,residual,covariance in (
        ("d1_minus_tstar",d1-tstar,d["C1"]),
        ("d2_minus_d1",d["d2"]-d1,d["C2"]),
    ):
        if summary["noise"][label] is not None:
            q_noise = oracle(covariance)(np.atleast_2d(residual))/N
            close(q_noise,summary["noise"][label]["chi2_per_point"])
    for label, target in (("d1",d1),("tstar",tstar)):
        center_score = oracle(cov)(raw["postfit_central"]-target)
        close(center_score,summary["published_member0_scores"][label]["chi2"])
    result = {"level":cfg["level"],"completed":len(actual),"selected":len(final),
              "max_abs_network_vs_n3fit_chi2_per_point":float(worst),
              "member_gate_met":bool(summary["minimum_statistics_members_met"])}
    if len(final)<2:
        assert summary["statistics"] is None
        return result
    s = np.load(output/"statistics.npz",allow_pickle=False)
    np.testing.assert_array_equal(s["point_ids"],d["points"])
    np.testing.assert_array_equal(s["member_ids"],final)
    e = s["sample_covariance"]
    close(s["mean"],mean)
    close(s["std"],np.std(pred,axis=0,ddof=1))
    close(e,np.cov(pred,rowvar=False,ddof=1))
    close(s["correlation"],np.corrcoef(pred,rowvar=False))
    lo,hi = np.quantile(pred,[.16,.84],axis=0)
    close(s["p16"],lo)
    close(s["p84"],hi)
    q = oracle(cov)
    b = q(mean-tstar)/N
    v = np.mean(q(pred-mean))/N
    delta = (q(mean-d1)-q(tstar-d1))/N
    m = summary["statistics"]
    for key,value in (("bias",b),("variance",v),("delta_chi2_per_point",delta)):
        close(value,m[key])
        close(value,m["native"][key])
    close(np.mean((lo <= tstar) & (tstar <= hi)),m["fraction_of_points_law_inside_pointwise_p16_p84"])
    rng = np.random.default_rng(cfg["seeds"]["bootstrap"])
    bootstrap = {"bias":[],"variance":[],"delta":[]}
    for selected in rng.integers(0,len(pred),size=(cfg["bootstrap_draws"],len(pred))):
        replicas = pred[selected]
        center = replicas.mean(axis=0)
        bootstrap["bias"].append(q(center-tstar)/N)
        bootstrap["variance"].append(np.mean(q(replicas-center))/N)
        bootstrap["delta"].append((q(center-d1)-q(tstar-d1))/N)
    for key,series in bootstrap.items():
        close(np.quantile(series,[.16,.5,.84]),m["member_bootstrap_p16_p50_p84"][key])
    assert np.linalg.matrix_rank(e) == m["sample_covariance_rank"] <= len(final)-1
    result.update(bias=float(b),variance=float(v),delta_chi2_per_point=float(delta),
                  prediction_covariance_rank=m["sample_covariance_rank"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("level1", type=Path)
    parser.add_argument("level2", type=Path)
    args = parser.parse_args()
    c1,c2 = [json.loads((args.inputs/f"level{level}.json").read_text()) for level in (1,2)]
    prepared = replay_preparation(args.prepared,c2,args.inputs)
    results = [replay_fit(folder,config,prepared) for folder,config in ((args.level1,c1),(args.level2,c2))]
    print(json.dumps({"noise_replay":"passed","fits":results},indent=2))


if __name__ == "__main__":
    main()
