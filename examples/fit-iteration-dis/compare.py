"""Recalculate fit scores and compare two runs on the fixed experimental matrix."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def qform(diff, covariance):
    residual = np.asarray(diff)
    solved = np.linalg.solve(covariance,residual.T).T
    return np.sum(residual*solved,axis=-1)/covariance.shape[0]


def score_round(arrays, metadata, study):
    for i,r in enumerate(arrays["planned_replicas"]):
        fit = metadata["members"][str(r)]
        pred = arrays["network"][i]
        pseudo = arrays["pseudodata"][i]
        cov = arrays["cov_fit"]
        mask = arrays["training_mask"][i]
        checks = {
            "erf_tr": qform((pred-pseudo)[mask],cov[np.ix_(mask,mask)]),
            "erf_vl": qform((pred-pseudo)[~mask],cov[np.ix_(~mask,~mask)]),
            "chi2": qform(pred-arrays["real"],cov),
        }
        for name,val in checks.items():
            np.testing.assert_allclose(val,fit["native"][name],rtol=study["tolerances"]["native_chi2_rel"],
                                       atol=study["tolerances"]["native_chi2_abs"])
            np.testing.assert_allclose(val,fit["recomputed_per_point"][name],rtol=1e-11,atol=1e-13)
    fixed = qform(arrays["postfit"]-arrays["real"], arrays["cov_common"])
    np.testing.assert_allclose(fixed,
        [metadata["common_fixed_central_chi2_per_point"],*metadata["common_fixed_error_members_chi2_per_point"]],
        rtol=1e-11,atol=1e-13)
    return fixed


def write_table(path, rows):
    with path.open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(first, second, study, output):
    with np.load(first/"predictions.npz") as loaded:
        one = dict(loaded)
    with np.load(second/"predictions.npz") as loaded:
        two = dict(loaded)
    meta = [json.loads((p/"analysis.json").read_text()) for p in (first,second)]
    for k in ("experiment","dataset","point_id","real","cov_common","t0_common"):
        np.testing.assert_array_equal(one[k],two[k])
    common = one["cov_common"]
    np.testing.assert_array_equal(common,one["cov_fit"])
    np.linalg.cholesky(common)
    np.testing.assert_allclose(two["t0_fit"],one["postfit"][0],rtol=1e-12,atol=2e-14)
    first_score,second_score = [score_round(a,m,study) for a,m in zip((one,two),meta,strict=True)]
    diag = np.sqrt(common.diagonal())
    shift = two["postfit"][0]-one["postfit"][0]
    t0_shift = two["t0_fit"]-one["t0_fit"]
    measured = {"paired_round_central_whitened_rms":float(np.sqrt(qform(shift,common))),
                "validation_median_ratio":meta[1]["median_validation_per_point"]/meta[0]["median_validation_per_point"]}
    flags={k:val<=study["stability_limits"][k+"_max"] for k,val in measured.items()}
    statistics = {"scope": "same experimental data and frozen round-1 t0 experimental covariance",
        "stability": {"limits":study["stability_limits"],"measurements":measured,"passed":flags},
        "t0_update": {
            "first":meta[0]["t0"],"second":meta[1]["t0"],"member":0,
            "whitened_rms":float(np.sqrt(qform(t0_shift,common))),
            "fitting_covariance_relative_frobenius_change":float(np.linalg.norm(two["cov_fit"]-common)
                                                               /np.linalg.norm(common)),
            "fitting_variance_ratio_range":[float(np.min(two["cov_fit"].diagonal()/common.diagonal())),
                                             float(np.max(two["cov_fit"].diagonal()/common.diagonal()))]},
        "rounds":[{"fit":m["fit"],"native_postfit_entries":len(m["postfit_mapping"]),
                   "training_median_chi2_per_point":m["median_training_per_point"],
                   "validation_median_chi2_per_point":m["median_validation_per_point"],
                   "common_member0_chi2_per_point":float(s[0]),
                   "common_replica_average_chi2_per_point":float(np.mean(s[1:])),
                   "common_replica_mean_prediction_chi2_per_point":m["common_fixed_replica_mean_chi2_per_point"]}
                  for m,s in zip(meta,(first_score,second_score),strict=True)],
        "numerical_status":"passed",
    }
    output.mkdir(parents=True,exist_ok=False)
    (output/"comparison.json").write_text(json.dumps(statistics,indent=2,allow_nan=False)+"\n")
    subsets = [("all",np.ones(len(diag),dtype=bool))]
    subsets += [(name,one["dataset"]==name) for name in dict.fromkeys(one["dataset"])]
    table = []
    for name,mask in subsets:
        local = common[np.ix_(mask,mask)]
        table.append({"dataset":name,"points":int(mask.sum()),
                      "round1_chi2_per_point":qform((one["postfit"][0]-one["real"])[mask],local),
                      "round2_chi2_per_point":qform((two["postfit"][0]-one["real"])[mask],local),
                      "central_whitened_rms_shift":float(np.sqrt(qform(shift[mask],local)))})
    write_table(output/"common-scores.csv",table)
    write_table(output/"points.csv",[
        {"dataset":d,"point":i,"experiment":e,"value":v,"sigma":s,"round1":p1,"round2":p2}
        for d,i,e,v,s,p1,p2 in zip(one["dataset"],one["point_id"],one["experiment"],one["real"],diag,
                                   one["postfit"][0],two["postfit"][0],strict=True)
    ])
    member_rows, exponent_rows = [],[]
    for round_index,summary in enumerate(meta,1):
        for r,details in summary["members"].items():
            original=details["native"]
            member_rows.append({"round":round_index,"replica":r,"published_member":details["postfit_member"],
                "train":original["erf_tr"],"validation":original["erf_vl"],"real_data_own_t0":original["chi2"],
                "real_data_common_t0":details["recomputed_per_point"]["common_real_full"],
                "best_epoch":original["best_epoch"],"stop_epoch":original["stop_epoch"],
                "veto":", ".join(details["failed_veto_checks"]),
                "pos_state":original["pos_state"],"largest_native_integrability":max(original["integrability"]),
                "constraint_negative_points":sum(x["negative_predictions"]
                                                 for x in details["native_constraint_diagnostics"]
                                                 if x["kind"]=="positivity")})
            exponent_rows.extend({"round":round_index,"replica":r,"flavour":f["fl"],"smallx":f["smallx"],
                                  "largex":f["largex"],"trainable":f["trainable"]}
                                 for f in original["preprocessing"])
    write_table(output/"training-veto.csv",member_rows)
    write_table(output/"realized-preprocessing.csv",exponent_rows)
    print(json.dumps(statistics,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("round1","round2","study","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    compare(a.round1,a.round2,json.loads(a.study.read_text()),a.output)


if __name__=="__main__":
    main()
