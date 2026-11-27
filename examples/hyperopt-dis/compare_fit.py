"""Compare selected and historical fits on one shared covariance and data axis."""

import argparse
import json
from pathlib import Path

import numpy as np


def score(theta,truth,c):
    residual=np.asarray(theta)-truth
    return np.sum(residual*np.linalg.solve(c,residual.T).T,axis=-1)/len(truth)


def compare(selected,previous,output):
    paths=[*previous,selected]
    records=[]
    common=None
    for path in paths:
        with np.load(path/"predictions.npz") as f:
            a=dict(f)
        if common is None:
            common=a
        for key in ("experiment","dataset","point_id","real","cov_common","t0_common"):
            np.testing.assert_array_equal(a[key],common[key])
        metrics=json.loads((path/"analysis.json").read_text())
        value=score(a["postfit"],a["real"],a["cov_common"])
        np.testing.assert_allclose(value,
            [metrics["common_fixed_central_chi2_per_point"],*metrics["common_fixed_error_members_chi2_per_point"]],
            rtol=1e-11,atol=1e-13)
        records.append({"fit":metrics["fit"],"points":len(a["real"]),"selected_replicas":len(value)-1,
                        "member0_chi2_per_point":float(value[0]),
                        "replica_mean_chi2_per_point":float(np.mean(value[1:])),
                        "median_train_own_pseudodata":metrics["median_training_per_point"],
                        "median_validation_own_pseudodata":metrics["median_validation_per_point"],
                        "off_node_original_gate_passed":metrics["off_node_original_gate_passed"]})
    with output.open("x") as out:
        json.dump({"evaluation":"same experimental centres, complete point axis and 4.3 round1 t0 covariance",
                   "role":"in-sample method diagnostic; training budgets and seeds differ",
                   "fits":records},out,indent=2)
    print(json.dumps(records,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("selected",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("previous",type=Path,nargs="+")
    a=p.parse_args()
    compare(a.selected,a.previous,a.output)


if __name__=="__main__":
    main()
