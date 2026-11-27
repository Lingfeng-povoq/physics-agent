"""Recompute the postfit cross scores and native bootstrap using saved NumPy arrays."""

import argparse
import json
from pathlib import Path

import numpy as np


def cross_scores(predictions,pseudodata,validation,covariance):
    rows=[]
    for p,mask in zip(predictions,validation,strict=True):
        residual=p[mask]-pseudodata[:,mask]
        c=covariance[np.ix_(mask,mask)]
        rows.append(np.sum(residual*np.linalg.solve(c,residual.T).T,axis=1)/mask.sum())
    return np.asarray(rows)


def resample(scores,training_validation,seed,draws,fraction):
    rng=np.random.RandomState(seed)
    n=len(scores)
    m=int(fraction*n)
    if m==0:
        raise ValueError("The native resampling fraction selects no members")
    indices=np.array([rng.randint(0,n,size=m) for _ in range(n*draws)])
    # Native sums the validation-minus-column-mean vector over the sampled
    # square. Its scalar mean is equal to mean(validation) - mean(square).
    boot=[]
    for sample in indices:
        section=scores[np.ix_(sample,sample)]
        boot.append(float(np.mean(training_validation[sample])-np.mean(section)))
    return indices,np.asarray(boot)


def verify(arrays,study):
    a=arrays
    validated=a["native_validation"]
    q=cross_scores(a["network_predictions"],a["pseudodata"],a["validation_masks"],a["covariance"])
    q_pdf=cross_scores(a["lhapdf_predictions"],a["pseudodata"],a["validation_masks"],a["covariance"])
    np.testing.assert_allclose(q,a["native_network_matrix"],rtol=2e-11,atol=1e-12)
    np.testing.assert_allclose(q_pdf,a["native_lhapdf_matrix"],rtol=2e-11,atol=1e-12)
    t=study["tolerances"]
    np.testing.assert_allclose(q.diagonal(),validated,rtol=t["native_chi2_rel"],atol=t["native_chi2_abs"])
    np.testing.assert_allclose(q_pdf.diagonal(),validated,rtol=t["lhapdf_diagonal_rel"],atol=t["lhapdf_diagonal_abs"])
    boot=study["bootstrap"]
    indices,expected=resample(q,validated,boot["seed"],boot["number_of_resamples"],boot["resampling_fraction"])
    np.testing.assert_array_equal(indices,a["bootstrap_indices"])
    np.testing.assert_allclose(expected,a["native_resamples"],rtol=2e-11,atol=1e-12)
    return {"network_diagonal_max_abs":float(np.max(abs(q.diagonal()-validated))),
            "lhapdf_diagonal_max_abs":float(np.max(abs(q_pdf.diagonal()-validated))),
            "native_bootstrap_mean":float(np.mean(a["native_resamples"])),
            "native_bootstrap_std":float(np.std(a["native_resamples"]))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arrays",type=Path)
    p.add_argument("study",type=Path)
    s=p.parse_args()
    with np.load(s.arrays) as a:
        print(json.dumps(verify(a,json.loads(s.study.read_text())),indent=2))


if __name__=="__main__":
    main()
