"""Replay saved LUX arrays and fit statistics independently of the native providers."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.integrate import trapezoid


def read_json(path):
    return json.loads(path.read_text())


def chisq(residual, matrix):
    lower = cholesky(matrix,lower=True)
    z = solve_triangular(lower,residual,lower=True)
    return float(z@z/len(z))


def contract_photon(x, row, f_basis):
    """Contract a dense EKO photon row in f, then multiply the result by x."""
    if row.shape != (len(x),f_basis.size) or f_basis.shape[1] != len(x):
        raise ValueError("Backward EKO photon row does not match its full flavor/x input")
    return (row*f_basis.ravel()).sum(axis=1)*x


def verify_photon(root, study):
    options = study["tolerances"]
    prec = dict(rtol=options["photon_evolution_rtol"],atol=options["photon_evolution_atol"])
    with np.load(root/"results/source-boundary.npz") as src:
        source = dict(src)
    np.testing.assert_array_equal(source["members"],study["members"])
    results = {}
    for index,member in enumerate(study["members"]):
        path = root/"results"/f"photon-{member}"
        record = read_json(path/"identity.json")
        with np.load(path/"arrays.npz") as cache:
            a = dict(cache)
        assert record["fit_member"] == record["source_member"] == member
        assert record["additional_errors"] is False and record["source_member_count"] == 101
        np.testing.assert_array_equal(a["x"],source["x"])
        np.testing.assert_array_equal(a["pids"],source["pids"])
        ph = list(a["pids"]).index(22)
        b = a["complete_input_f"]
        np.testing.assert_array_equal(np.delete(b,ph,axis=0),np.delete(source["source_qcd_f"][index],ph,axis=0))
        np.testing.assert_array_equal(b[ph],a["gamma_qin"])
        if record.get("recovered_native_cache",False):
            np.testing.assert_array_equal(a["xgamma_qin"],a["gamma_qin"]*a["x"])
        else:
            np.testing.assert_array_equal(a["gamma_qin"],a["xgamma_qin"]/a["x"])
        # Independent explicit row contraction, using the full archived input vector.
        output = contract_photon(a["x"],a["photon_operator_row"],b)
        np.testing.assert_allclose(output,a["xgamma_q0"],**prec)
        np.testing.assert_allclose(trapezoid(output,a["x"]),a["p_gamma_native_q0"],**prec)
        c = root/"inputs"/"photon-cache"/f"replica_{member}.npz"
        if sha256(c.read_bytes()).hexdigest()!=record["cache"]["sha256"]:
            raise ValueError("Archived native cache hash differs from the generated resource")
        with np.load(c) as archive:
            np.testing.assert_array_equal(archive["photon_qin"],a["gamma_qin"])
        chosen = a["precision_indices"]
        np.testing.assert_allclose(chosen,study["fine_indices"] if member==study["fine_member"] else [],
                                   rtol=0,atol=0)
        np.testing.assert_allclose(a["xgamma_fine"],a["xgamma_qin"][chosen],
                                   rtol=options["fiatlux_rtol"],atol=options["fiatlux_atol"])
        result={"source_member":member,"native_p_gamma_Q0":float(a["p_gamma_native_q0"]),
                "trapezoid_p_gamma_Qin":float(trapezoid(a["xgamma_qin"],a["x"])),
                "backward_contraction_max_abs":float(np.max(np.abs(output-a["xgamma_q0"]))),
                "mixing_max_abs_xgamma":float(np.max(np.abs(output-a["x"]*a["gamma_q0_photon_only"])))}
        if len(chosen):
            result["tightened_epsilon_max_abs"]=float(np.max(np.abs(a["xgamma_fine"]-a["xgamma_qin"][chosen])))
        results[str(member)]=result
    return results


def verify_fits(root, study, photon):
    info = read_json(root/"results/analysis/analysis.json")
    with np.load(root/"results/analysis/predictions.npz") as loaded:
        a = dict(loaded)
    cov = a["fitting_covariance"]
    data = a["experimental_data"]
    np.testing.assert_array_equal(a["replica_id"],study["members"])
    if len(set(zip(a["dataset"],a["point_id"],strict=True))) != len(data):
        raise ValueError("Duplicate physical point IDs")
    np.testing.assert_allclose(a["l2_like"],a["expected_pseudodata"],rtol=1e-13,atol=1e-13)
    np.testing.assert_array_equal(a["mask"],a["training_mask"])
    with np.load(root/"results/source-boundary.npz") as source:
        pids = source["pids"].tolist()
    limits = study["tolerances"]
    maximum = 0.
    for pos,member in enumerate(study["members"]):
        native=info["members"][str(member)]
        expected = photon[str(member)]["native_p_gamma_Q0"]
        v=a["msr_xf"][pos]@a["msr_weights"][pos]
        norm=v[[pid!=22 for pid in pids]].sum()+expected
        np.testing.assert_allclose(norm,1.,rtol=0.,atol=limits["native_normalization_atol"])
        np.testing.assert_allclose(norm,native["momentum_normalization"]["native_total"],rtol=0.,atol=1e-13)
        residual=a["pred"][pos]-a["l2_like"][pos]
        mask=a["mask"][pos]
        R=[chisq(residual[mask],cov[np.ix_(mask,mask)]),
           chisq(residual[~mask],cov[np.ix_(~mask,~mask)]),
           chisq(a["pred"][pos]-data,cov)]
        np.testing.assert_allclose(R,native["native_scores_train_val_common"],
                                   rtol=limits["loss_rtol"],atol=limits["loss_atol"])
        maximum=max(maximum,float(np.max(np.abs(np.asarray(R)-native["native_scores_train_val_common"]))))
        local = root/"native-fit"/study["name"]/"nnfit"/f"replica_{member}"/"weights.weights.h5"
        assert sha256(local.read_bytes()).hexdigest() == native["restored_weight_sha256"]
        assert native["captured_photon"]["source_member"]==member
    mean=a["published"][1:].mean(axis=0)
    np.testing.assert_allclose(a["published"][0],mean,rtol=limits["grid_rtol"],atol=limits["grid_atol"])
    np.testing.assert_allclose(chisq(a["published"][0]-data,cov),info["postfit_chi2_per_point"],atol=1e-11,rtol=1e-11)
    return {"points":len(data),"loss_replay_max_abs":maximum,"accepted":a["postfit_origins"].tolist(),
            "all_planned_members":study["members"], "published_center_chi2_per_point":info["postfit_chi2_per_point"]}


def verify(root,study,out):
    photon = verify_photon(root,study)
    fitter = verify_fits(root,study,photon)
    with np.load(root/"results/publication/forward-nodes.npz") as recovered:
        independent,native=recovered["independent_xf"],recovered["lhapdf_xf"]
        np.testing.assert_allclose(native,independent,rtol=study["tolerances"]["qed_output_node_rtol"],
                                   atol=study["tolerances"]["qed_output_node_atol"])
        maxdiff=float(np.max(np.abs(native-independent)))
    moments=read_json(root/"results/publication/moments.json")
    for row in moments:
        for name in ("photon","total"):
            p=row[name]
            np.testing.assert_allclose(p["value"],p["in_grid"]+p["outside_grid"],atol=1e-15,rtol=1e-12)
    result={"photon_members":photon,"fit":fitter,"forward_nodes_max_abs":maxdiff,
            "max_grid_total_momentum_minus_unity":max(abs(x["total"]["in_grid"]-1) for x in moments),
            "max_finite_low_x_probe_momentum":max(abs(x["total"]["below_grid"]) for x in moments)}
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(f"Replayed four complete photon rows and four saved-weight fit records, {fitter['points']} points",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("root","study","output"):
        parser.add_argument(field,type=Path)
    a=parser.parse_args()
    verify(a.root,read_json(a.study),a.output)
