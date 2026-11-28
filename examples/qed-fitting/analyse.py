"""Recover the complete photon-aware network and assess native DIS fits."""

import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys

import lhapdf
import numpy as np
from eko.basis_rotation import flavor_basis_pids
from scipy.linalg import cholesky, solve_triangular
from validphys.convolution import FK_FLAVOURS, central_predictions, predictions
from validphys.fkparser import load_fktable
import yaml

from photon import native_inputs
from physics_agent.tools.nnpdf import local_api


def helpers():
    root = Path(__file__).resolve().parents[1]
    directory = root/"theory-covariance"
    sys.path.insert(0,str(directory))
    try:
        return runpy.run_path(str(directory/"audit.py"))
    finally:
        sys.path.pop(0)


def restore(card, study, replica, weights):
    from n3fit.model_gen import ReplicaSettings, generate_pdf_model
    from n3fit.msr import gen_integration_input
    from n3fit.vpinterface import N3PDF
    from validphys.n3fit_data import replica_nnseed
    from validphys.photon.compute import Photon, XGRID

    theory, lux, _ = native_inputs(study)
    photon = Photon(theory,lux,[replica],q_in=study["q_in"])
    params, fitting = card["parameters"],card["fitting"]
    seed = replica_nnseed(replica,card["nnseed"])
    model_settings = ReplicaSettings(seed=seed,nodes=params["nodes_per_layer"],
        activations=params["activation_per_layer"],initializer=params["initializer"],
        architecture=params["layer_type"],dropout_rate=params["dropout"])
    model = generate_pdf_model([model_settings],flav_info=fitting["basis"],fitbasis=fitting["fitbasis"],
                               impose_sumrule=card["impose_sumrule"],photons=photon).split_replicas()[0]
    model.load_weights(weights)
    if not model.get_layer_re("add_photon"):
        raise ValueError("Restored PDF has no native photon layer")
    net = N3PDF(model,fit_basis=fitting["basis"],name=f"qed-restored-{replica}",Q=study["q0"])
    xf = lambda pids,x: net.load_t0().grid_values(pids,x,[study["q0"]])[0,:,:,0]
    x, w = [arr.ravel() for arr in gen_integration_input(2000)]
    pids = list(flavor_basis_pids)
    native_xf = xf(pids,x)
    vector_momenta = native_xf@w
    ind = pids.index(22)
    native_photon = float(photon.integral[0])
    total = float(vector_momenta.sum()-vector_momenta[ind]+native_photon)
    np.testing.assert_allclose(total,1.,rtol=0.,atol=study["tolerances"]["native_normalization_atol"])
    np.testing.assert_allclose(xf([22],XGRID)[0],photon.interpolator[0](XGRID),atol=1e-7,rtol=1e-6)
    valence = [(native_xf[pids.index(k)]-native_xf[pids.index(-k)])@(w/x) for k in (1,2,3,4,5,6)]
    np.testing.assert_allclose(valence,[1.,2.,0.,0.,0.,0.],rtol=0.,
                               atol=study["tolerances"]["native_normalization_atol"])
    return net,dict(native_photon=native_photon,native_quark_gluon=total-native_photon,native_total=total,
                    native_valence=list(map(float,valence))),{"msr_x":x,"msr_weights":w,"msr_xf":native_xf}


def score(residual,covariance):
    white = solve_triangular(cholesky(covariance,lower=True),residual,lower=True)
    return float(white@white/len(white))


def read_card(path):
    return yaml.safe_load(path.read_text())


def postfit_mapping(fit, planned):
    path = fit/"postfit"
    links = sorted((int(p.name.rsplit("_",1)[1]),int(p.resolve().name.rsplit("_",1)[1]))
                   for p in path.glob("replica_*") if p.is_symlink())
    veto = json.loads((path/"veto_count.json").read_text())
    ordered = sorted(planned,key=lambda r:f"replica_{r}")
    expected = [r for r,ok in zip(ordered,veto["Total"],strict=True) if ok]
    if links != list(enumerate(expected,1)):
        raise ValueError("Unexpected postfit published ordering")
    return links,veto,ordered


def fk_photon_terms(ds,pdf,axis):
    results = []
    records = []
    for dataset in ds:
        (spec,) = dataset.fkspecs
        fk = spec.load_with_cuts(dataset.cuts)
        if fk.hadronic or dataset.op != "NULL":
            raise ValueError("This photon-term audit is restricted to a single linear DIS FK")
        weights = fk.sigma
        ids = [i for _,name,i in axis if name==dataset.name]
        term = np.zeros(len(ids))
        use = fk.sigma[0].to_numpy() if 0 in weights.columns else np.zeros(len(weights))
        if np.any(use):
            xind = weights.index.get_level_values(1).to_numpy()
            xf = pdf.load_t0().grid_values([22],fk.xgrid,[fk.Q0])[0,0,:,0]
            groups = weights.index.get_level_values(0).to_numpy()
            take = {point:index for index,point in enumerate(ids)}
            np.add.at(term,[take[j] for j in groups],use*xf[xind])
        records.append({"dataset":dataset.name,"fk_columns":list(map(int,weights.columns)),
                        "column_0_native_label":str(FK_FLAVOURS[0]),
                        "photon_nonzero_coefficients":int(np.count_nonzero(use)),
                        "photon_term_max_abs":float(np.max(np.abs(term)))})
        results.append(term)
    return np.concatenate(results),records


def analyse(root, study, pretrain, photon_dir, out):
    import keras
    from n3fit.backends import set_initial_state

    tool = helpers()
    level0 = tool["level0"]
    fit = root/study["name"]
    card = read_card(fit/"filter.yml")
    api = local_api()
    set_initial_state(debug=card["debug"],max_cores=1,double_precision=False)
    lhapdf.setVerbosity(0)
    with np.load(pretrain) as f:
        base = dict(f)
    ds=[api.dataset(dataset_input=item,**level0["dataset_args"](card)) for item in card["dataset_inputs"]]
    planned = study["members"]
    arrays,records = {},{}
    out.mkdir(parents=True)
    aliases=level0["fit_readbacks"](fit,out,planned)
    mapping,veto,ordered = postfit_mapping(fit,planned)
    ids=base["point_id"]
    data=base["experimental_data"]
    cov=base["fitting_covariance"]
    axis=[(str(g),str(d),int(i)) for g,d,i in zip(base["experiment"],base["dataset"],ids,strict=True)]
    legacy=[d.commondata.legacy_names[0] if d.commondata.legacy_names else d.name for d in ds]
    pub=api.pdf(pdf=fit.name)
    native_pub=tool["convolution"](ds,pub,axis,False)
    np.testing.assert_equal(native_pub.shape,(len(mapping)+1,len(data)))
    native_t0 = api.pdf(pdf=study["t0_pdf"])
    tol = study["tolerances"]
    saved_group_opts={"seeds":{k:card[k] for k in ("trvlseed","nnseed","mcseed")},
                      "same_trvl_per_replica":card["same_trvl_per_replica"],
                      "tolerances":{"matrix_abs":tol["matrix_atol"],"matrix_rel":tol["matrix_rtol"]}}
    grid_tol={"grid_readback_abs":tol["grid_atol"],"grid_readback_rel":tol["grid_rtol"]}
    kinetics=[]
    for dataset in ds:
        expected = [i for _,name,i in axis if name==dataset.name]
        kin = dataset.commondata.metadata.load_kinematics(fill_to_three=False).xs("mid",axis=1,level=1)
        kinetics.extend(kin.loc[np.array(expected)+1,["x","Q2","y"]].to_numpy())
    for index,replica in enumerate(planned):
        rep = fit/"nnfit"/f"replica_{replica}"
        meta = json.loads((rep/f"{fit.name}.json").read_text())
        weight = rep/card["save"]
        runtime = json.loads((root/f"capture-replica-{replica}/native-photon.json").read_text())
        origin = json.loads((photon_dir/f"photon-{replica}/identity.json").read_text())
        if runtime["cache_sha256"] != origin["cache"]["sha256"] or runtime["source_member"] != origin["source_member"]:
            raise ValueError("Training photon was not the pinned generated resource")
        # Native captures are stored beside the NativeFit stage receipts.
        target,mask,seed,draws,group=tool["saved_group"](root,replica,axis,legacy,saved_group_opts,data,cov)
        np.testing.assert_array_equal(mask,base["training_mask"][index])
        np.testing.assert_allclose(target,base["expected_pseudodata"][index],rtol=1e-13,atol=1e-13)
        tool["saved_pseudo"](rep,axis,replica,target,mask)
        net,sums,msr=restore(card,study,replica,weight)
        np.testing.assert_allclose(sums["native_photon"],runtime["native_photon_momentum"],rtol=0,atol=1e-13)
        pred=tool["convolution"](ds,net,axis,True)
        evolved=tool["convolution"](ds,api.pdf(pdf=aliases[replica]),axis,True)
        used = next((member for member,orig in mapping if orig==replica),None)
        if used is not None:
            np.testing.assert_allclose(evolved,native_pub[used],rtol=2e-14,atol=2e-14)
        eko=level0["check_boundary"](fit,net,lhapdf.mkPDF(aliases[replica],0),study["q0"],grid_tol,replica)
        scores=[score((pred-target)[mask],cov[np.ix_(mask,mask)]),
                score((pred-target)[~mask],cov[np.ix_(~mask,~mask)]),score(pred-data,cov)]
        native_scores=[meta[key] for key in ("erf_tr","erf_vl","chi2")]
        np.testing.assert_allclose(scores,native_scores,atol=tol["loss_atol"],rtol=tol["loss_rtol"])
        term,fk= fk_photon_terms(ds,net,axis)
        off=evolved-pred
        records[replica]={"native":meta,"captured_photon":runtime,"restored_weight_sha256":sha256(weight.read_bytes()).hexdigest(),
            "published_member":used,"vetoes":[key for key,flags in veto.items() if isinstance(flags,list)
                                              and key!="Total" and not flags[ordered.index(replica)]],
            "momentum_normalization":sums,"scores_train_val_common":scores,"native_scores_train_val_common":native_scores,
            "grid_node_check":eko,"stage_sampling_calls":draws,"sampling_seed":seed,"group":group,
            "off_node_max_abs":float(np.max(np.abs(off))),
            "off_node_points_outside_original_tolerance":int(np.count_nonzero(
                      ~np.isclose(evolved,pred,atol=tol["grid_atol"],rtol=tol["grid_rtol"]))),
            "fk_photon_input_columns":fk}
        for key,value in {"pred":pred,"evolved":evolved,"l2_like":target,"mask":mask,
                          "photon_fk_term":term,**msr}.items():
            arrays.setdefault(key,[]).append(value)
        central_predictions.cache_clear()
        del net
        keras.backend.clear_session()
        gc.collect()
        print(f"Recovered native QED network replica {replica} and verified covariance scores",flush=True)
    np.testing.assert_allclose(native_pub[0],native_pub[1:].mean(axis=0),**{
         "atol":tol["grid_atol"],"rtol":tol["grid_rtol"]})
    np.savez_compressed(out/"predictions.npz",**arrays,**base,kinematics=kinetics,published=native_pub,
                        postfit_origins=[r for _,r in mapping])
    info={"members":records,"postfit_original_ids":mapping,"t0_pdf":study["t0_pdf"],
          "covariance_label":"one fixed t0 experimental matrix at the published QED member 0",
          "points":len(data),"q0":study["q0"],"postfit_chi2_per_point":score(native_pub[0]-data,cov),
          "mean_restored_chi2_per_point":score(np.array(arrays["pred"])[[planned.index(r) for _,r in mapping]].mean(axis=0)-data,cov)}
    (out/"analysis.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("root","study","pretrain","photons","output"):
        parser.add_argument(key,type=Path)
    a=parser.parse_args()
    analyse(a.root,json.loads(a.study.read_text()),a.pretrain,a.photons,a.output)
