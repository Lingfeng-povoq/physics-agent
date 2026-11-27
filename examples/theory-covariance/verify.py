"""Independent NumPy checks for the low-rank toy and saved matched fits."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def chi2(residual, covariance):
    r = np.asarray(residual)
    return np.sum(r * np.linalg.solve(covariance, r.T).T, axis=-1)


def toy():
    c = np.array([[2., .3, .1], [.3, 1., .2], [.1, .2, .7]])
    b = np.array([[.5, .0], [-.2, .3], [.1, -.4]])
    r = np.array([1.1, -.7, .24])
    perm = np.array([2, 0, 1])
    base = chi2(r, c)
    rows = []
    for rank in (0, 1, 2):
        factor = b[:, :rank]
        total = c + factor @ factor.T
        cp = np.linalg.solve(c, factor)
        w = factor.T @ np.linalg.solve(c, r)
        woodbury = base - w @ np.linalg.solve(np.eye(rank) + factor.T @ cp, w)
        direct = chi2(r, total)
        reordered = chi2(r[perm], total[np.ix_(perm, perm)])
        np.testing.assert_allclose([woodbury, reordered], direct, atol=1e-13, rtol=1e-13)
        if rank == 0:
            np.testing.assert_equal(direct, base)
        rows.append({"rank": rank, "direct": direct, "woodbury": woodbury, "permuted": reordered})
    return rows


def verify(a, study, result):
    tol = study["tolerances"]
    t = dict(rtol=tol["matrix_rel"], atol=tol["matrix_abs"])
    c, s, b = (a[k] for k in ("c_exp", "s_theory", "theory_factors"))
    np.testing.assert_allclose(s, b @ b.T, **t)
    assert np.linalg.eigvalsh(s)[0] >= -np.finfo(float).eps*len(s)*np.linalg.norm(s, 2)
    np.linalg.cholesky(c)
    np.linalg.cholesky(c+s)
    np.testing.assert_allclose(a["native_fitting_covariance"], [c,c+s], **t)
    for i, name in enumerate(study["names"]):
        target = a[f"{name}_pseudodata"]
        for j, original in enumerate(study["replicas"]):
            seed = int(a[f"{name}_group_seed"][j])
            covariance = a[f"{name}_sampling_covariance"][j]
            factor = np.linalg.cholesky(covariance)
            expected = a["experimental"] + factor @ np.random.default_rng(seed).normal(size=len(c))
            np.testing.assert_allclose(expected, target[j], atol=1e-13, rtol=1e-13)
            delta = a[f"{name}_network"][j] - target[j]
            mask = a[f"{name}_train_mask"][j]
            cfit = a["native_fitting_covariance"][i]
            row = result["fits"][name]["members"][str(original)]
            expected = [chi2(delta[mask],cfit[np.ix_(mask,mask)])/mask.sum(),
                        chi2(delta[~mask],cfit[np.ix_(~mask,~mask)])/(~mask).sum(),
                        chi2(a[f"{name}_network"][j]-a["experimental"],cfit)/len(c)]
            actual = [row["native"][k] for k in ("erf_tr","erf_vl","chi2")]
            np.testing.assert_allclose(expected, actual, atol=tol["native_chi2_abs"], rtol=tol["native_chi2_rel"])
    centres = [a["t0_prediction"], *(a[f"{n}_postfit"][0] for n in study["names"])]
    scores = [[chi2(p-a["experimental"], cov)/len(c) for cov in (c,c+s)] for p in centres]
    np.testing.assert_allclose(scores, result["fixed_evaluation_per_point"], atol=1e-13, rtol=1e-13)
    return {"toy": toy(), "fixed_evaluation_per_point": scores, "status": "passed"}



def captured_precision(a, study, report, native):
    """Check every captured provider invocation, not just the merged array."""
    rows = []
    for arm,name in enumerate(study["names"]):
        covariance = a["native_fitting_covariance"][arm]
        for j,replica in enumerate(study["replicas"]):
            capture = native/name/f"capture-replica-{replica}"
            own = report["fits"][name]["members"][str(replica)]
            with np.load(capture/"fitting.npz") as recorded:
                fitted = recorded["covariance"]
                np.testing.assert_array_equal(recorded["training_mask"],a[f"{name}_train_mask"][j])
                np.testing.assert_allclose(fitted,covariance,atol=2e-15,rtol=2e-11)
            files=sorted(capture.glob("sampling-*.npz"))
            assert len(files)==own["captured_sampling_calls"]
            cov_diff,factor_diff,pseudo_diff=[],[],[]
            for path in files:
                with np.load(path) as sample:
                    native_cov=sample["covariance"]
                    np.testing.assert_allclose(native_cov,covariance,atol=2e-15,rtol=2e-11)
                    factor=sample["factor"]
                    np.testing.assert_allclose(factor@factor.T,native_cov,atol=2e-15,rtol=2e-11)
                    assert int(sample["seed"])==int(a[f"{name}_group_seed"][j])
                    expected=sample["target"]+np.linalg.cholesky(covariance)@np.random.default_rng(
                        int(sample["seed"])).normal(size=len(covariance))
                    np.testing.assert_allclose(expected,sample["generated"],atol=1e-13,rtol=1e-13)
                    np.testing.assert_allclose(expected,a[f"{name}_pseudodata"][j],atol=1e-13,rtol=1e-13)
                    cov_diff.append(np.max(abs(covariance-native_cov)))
                    factor_diff.append(np.max(abs(factor@factor.T-native_cov)))
                    pseudo_diff.append(np.max(abs(expected-sample["generated"])))
            native_scores=[own["native"][k] for k in ("erf_tr","erf_vl","chi2")]
            rows.append({"fit":name,"replica":replica,"postfit_member":own["public_member"],
                         "sampling_calls":len(files),
                         "fit_covariance_max_abs":np.max(abs(covariance-fitted)),
                         "sampling_covariance_max_abs":max(cov_diff),
                         "factor_reconstruction_max_abs":max(factor_diff),
                         "pseudodata_replay_max_abs":max(pseudo_diff),
                         "native_chi2_per_point_max_abs":np.max(abs(np.asarray(native_scores)-own["expected_scores"])),
                         "off_node_max_abs":np.max(abs(a[f"{name}_evolved"][j]-a[f"{name}_network"][j])),
                         "off_node_failures":len(own["off_node_failures"])})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("arrays", "study", "summary"):
        p.add_argument(key,type=Path)
    p.add_argument("--native-fits",type=Path)
    p.add_argument("--precision",type=Path)
    a = p.parse_args()
    if (a.native_fits is None)!=(a.precision is None):
        p.error("Provide --native-fits and --precision together")
    study=json.loads(a.study.read_text())
    summary=json.loads(a.summary.read_text())
    with np.load(a.arrays) as arrays:
        print(json.dumps(verify(arrays,study,summary),indent=2))
        if a.native_fits is not None:
            rows=captured_precision(arrays,study,summary,a.native_fits)
            with a.precision.open("x",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


if __name__=="__main__":
    main()
