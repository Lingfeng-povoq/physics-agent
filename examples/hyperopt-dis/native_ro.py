"""Evaluate the installed native R_O on the fitted, explicitly ordered inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from ruamel.yaml import YAML
from validphys.api import API
from validphys.fitdata import fit_code_version, replica_data, replica_paths
from validphys.overfit_metric import (array_expected_overfitting, calculate_chi2s_per_replica,
                                      fit_overfitting_summary)

from verify_ro import resample,verify


def evaluate(fit_path, analysis_dir, study, out):
    fit=API.fit(fit=fit_path.name)
    pdf=API.pdf(pdf=fit_path.name)
    assert fit.path.resolve()==fit_path.resolve()
    raw=json.loads((analysis_dir/"analysis.json").read_text())
    with np.load(analysis_dir/"predictions.npz") as handle:
        a=dict(handle)
    paths=replica_paths(fit)
    ids=[int(p.resolve().name.rsplit("_",1)[1]) for p in paths]
    assert len(ids)>=study["postfit"]["minimum"] and len(ids)==pdf.get_members()-1
    np.testing.assert_array_equal(ids,a["postfit_origins"])
    assert ids==list(raw["postfit_mapping"].values())
    source_ids=np.array([int(np.flatnonzero(a["planned_replicas"]==r)[0]) for r in ids])
    # Use the covariance producer's experimental group. The reader's
    # default diagonal-basis context changes these identical points to ALL.
    saved=API.read_pdf_pseudodata(fit=fit.name,pdf=pdf.name,use_cuts="fromfit",
                                 diagonal_basis=False,metadata_group="experiment")
    assert len(saved)==len(ids)
    axis=pd.MultiIndex.from_arrays([a[k] for k in ("experiment","dataset","point_id")],
                                   names=["group","dataset","id"])
    for member, index, spec in zip(ids, source_ids, saved, strict=True):
        d=spec.pseudodata
        assert d.columns.tolist()==[f"replica {member}"]
        assert d.index.is_unique and set(d.index)==set(axis)
        np.testing.assert_allclose(d.loc[axis].iloc[:,0],a["pseudodata"][index],rtol=1e-13,atol=1e-14)
        expected=axis[~a["training_mask"][index]]
        assert spec.val_idx.equals(expected)
    c=pd.DataFrame(a["cov_fit"],index=axis,columns=axis)
    original=YAML(typ="safe").load(fit_path/"filter.yml")
    ds_inputs=API.data_input(dataset_inputs=original["dataset_inputs"])
    fit_infos=replica_data(fit,paths)
    native_validation=np.array([x.validation for x in fit_infos])
    versions=fit_code_version(fit)

    def matrix(predictions):
        frames=[]
        for ds in ds_inputs:
            mask=a["dataset"]==ds.name
            frames.append(pd.DataFrame(predictions[:,mask].T,
                index=pd.Index(a["point_id"][mask],name="data"),columns=range(len(ids)+1)))
        return calculate_chi2s_per_replica(pdf,versions,saved,frames,ds_inputs,c)

    network_values=a["network"][source_ids]
    q=matrix(np.vstack([a["postfit"][0],network_values]))
    q_pdf=matrix(a["postfit"])
    b=study["bootstrap"]
    settings=dict(number_of_resamples=b["number_of_resamples"],resampling_fraction=b["resampling_fraction"])
    np.random.seed(b["seed"])
    native_resamples=array_expected_overfitting(q,fit_infos,**settings)
    summary=fit_overfitting_summary(fit,native_resamples)
    indices,_=resample(q,native_validation,b["seed"],b["number_of_resamples"],b["resampling_fraction"])
    arrays={"axis_dataset":a["dataset"],"axis_point_id":a["point_id"],"axis_group":a["experiment"],
            "original_replicas":ids,"postfit_members":np.arange(1,len(ids)+1),"covariance":a["cov_fit"],
            "pseudodata":a["pseudodata"][source_ids],"validation_masks":~a["training_mask"][source_ids],
            "network_predictions":network_values,"lhapdf_predictions":a["postfit"][1:],
            "native_validation":native_validation,"native_network_matrix":q,"native_lhapdf_matrix":q_pdf,
            "bootstrap_indices":indices,"native_resamples":native_resamples}
    checks=verify(arrays,study)
    out.mkdir(exist_ok=False)
    np.savez_compressed(out/"overfit.npz",**arrays)
    pd.DataFrame(q,index=ids,columns=ids).rename_axis("PDF original replica").to_csv(out/"cross-chi2.csv")
    summary.to_csv(out/"native-overfit-summary.csv")
    (out/"overfit.json").write_text(json.dumps({"status":"passed",**checks,"fit":fit.name,
            "covariance":"fitting t0 experimental matrix; each row uses its validation principal submatrix",
            "original_replicas":ids,"bootstrap":{**b,"total_draws":len(native_resamples),
            "indices_per_draw":indices.shape[1],"std_ddof":0},
            "native_observed_validation":native_validation.tolist(),
            "unresampled_native_convention":float(native_validation.mean()-q.mean()),
            "bootstrap_p16_p50_p84":np.percentile(native_resamples,[16,50,84]).tolist(),
            "network_lhapdf_matrix_max_abs":float(np.max(abs(q-q_pdf)))},indent=2,allow_nan=False)+"\n")
    print(json.dumps(checks,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("fit","analysis","study","out"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    evaluate(a.fit,a.analysis,json.loads(a.study.read_text()),a.out)


if __name__=="__main__":
    main()
