"""Audit matched n3fit arms from source vectors, actual inputs and saved weights."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy

import lhapdf
import numpy as np
import pandas as pd
from ruamel.yaml import YAML
from validphys.api import API
from validphys.convolution import central_predictions, predictions
from validphys.core import DataGroupSpec
from validphys.results import DataResult, ThPredictionsResult, abs_chi2_data

from physics_agent.state.records import sha256
from verify import chi2, toy, verify

level0 = runpy.run_path(str(Path(__file__).resolve().parents[1]/"analyse-level0-fit.py"))


def labelled_matrix(path):
    table = pd.read_csv(path, sep="\t", header=[0,1,2], index_col=[0,1,2])
    index = [(g,d,int(i)) for g,d,i in table.index]
    assert len(index)==len(set(index)) and index==[(g,d,int(i)) for g,d,i in table.columns]
    return index, table.to_numpy()


def theory_and_experiment(source, factors_path, axis, real, t0, study):
    with np.load(factors_path) as source_b:
        keys = list(zip(source_b["dataset"],source_b["point_id"],strict=True))
        lookup = {key:j for j,key in enumerate(keys)}
        indices = [lookup[(d,i)] for _,d,i in axis]
        factors = source_b["factors"][indices]
    assert len(lookup)==len(keys)
    y = YAML(typ="safe")
    uncorrelated = np.zeros(len(axis))
    correlated = {}
    source_names = []
    for dataset in study["datasets"]:
        folder = dataset.rsplit("_",1)[0]
        root = source / "published_commondata" / folder
        meta = y.load(root/"metadata.yaml")
        spec = meta["implemented_observables"][0]
        (file,) = spec["variants"][study["variant"]]["data_uncertainties"]
        original = y.load(root/file)
        pure = y.load(source/"experimental_commondata"/folder/file)
        source_names.extend(k for k,v in original["definitions"].items()
                            if v["type"].startswith(study["source_prefix"]))
        take = [j for j,(_,d,_) in enumerate(axis) if d==dataset]
        ids = [axis[j][2] for j in take]
        centre = y.load(root/spec["data_central"])["data_central"]
        np.testing.assert_allclose(real[take], np.asarray(centre)[ids], atol=1e-15, rtol=1e-14)
        for key, definition in original["definitions"].items():
            typ = definition["type"]
            shift = np.asarray([original["bins"][i][key] for i in ids])
            if typ.startswith(study["source_prefix"]):
                assert key not in pure["definitions"]
                column = int(typ[len(study["source_prefix"]):])
                np.testing.assert_array_equal(factors[take,column],shift)
                continue
            assert pure["definitions"][key]==definition
            np.testing.assert_array_equal(shift,[pure["bins"][i][key] for i in ids])
            if definition["treatment"]=="MULT":
                shift = shift * t0[take] / real[take]
            else:
                assert definition["treatment"]=="ADD"
            if typ=="UNCORR":
                uncorrelated[take] += shift**2
            else:
                vector = correlated.setdefault(typ,np.zeros(len(axis)))
                vector[take] = shift
    assert len(source_names)==study["deuteron_factors"]
    c = np.diag(uncorrelated)
    for v in correlated.values():
        c += np.outer(v,v)
    return c, factors, correlated


def inputs(exp, theory, source, study):
    y = YAML(typ="safe")
    card = y.load(exp/"filter.yml")
    other = y.load(theory/"filter.yml")
    assert not any(k in card for k in ("closuretest","theorycovmatconfig"))
    for k in ("dataset_inputs","theory","datacuts","parameters","fitting","positivity","integrability",
              "data_grouping","genrep","mcseed","nnseed","trvlseed","use_t0_sampling","separate_multiplicative"):
        assert card[k]==other[k]
    for switch in ("use_thcovmat_in_fitting","use_thcovmat_in_sampling"):
        assert card[switch] is False and other["theorycovmatconfig"][switch] is True
    def covariance(fit):
        (p,)=(fit/"tables").glob("*fitting_covmat_table.csv")
        return labelled_matrix(p)
    axis, plain = covariance(exp)
    axis2, total = covariance(theory)
    assert [row[1:] for row in axis] == [row[1:] for row in axis2]
    args = level0["dataset_args"](card)
    ds = [API.dataset(dataset_input=item,**args) for item in card["dataset_inputs"]]
    legacy = []
    t0_pdf = API.pdf(pdf=study["t0"])
    real, t0 = [], []
    for dataset in ds:
        ids = [i for _,name,i in axis if name==dataset.name]
        raw = dataset.load_commondata()
        np.testing.assert_array_equal(raw.central_values.index.to_numpy()-1,ids)
        p = central_predictions(dataset,t0_pdf)
        np.testing.assert_array_equal(p.index,ids)
        real.extend(raw.central_values.to_numpy())
        t0.extend(p[0].to_numpy())
        for arm in (exp, theory):
            path = arm/"filter"/dataset.name
            np.testing.assert_array_equal(np.loadtxt(path/f"FKMASK_{dataset.name}.dat",dtype=int), ids)
            np.testing.assert_allclose(y.load(path/f"filtered_data_{dataset.name}.yaml")["data_central"],
                                       raw.central_values,atol=1e-15,rtol=1e-14)
        legacy.append(raw.legacy_names[0] if raw.legacy_names else raw.setname)
    c,b,sys = theory_and_experiment(source,source/"published_factors.npz",axis,np.asarray(real),np.asarray(t0),study)
    t = study["tolerances"]
    eps = dict(rtol=t["matrix_rel"],atol=t["matrix_abs"])
    s = b @ b.T
    np.testing.assert_allclose(plain,c,**eps)
    np.testing.assert_allclose(total,c+s,**eps)
    (p,)=(theory/"tables").glob("*user_covmat.csv")
    thaxis, used = labelled_matrix(p)
    assert [row[1:] for row in thaxis]==[row[1:] for row in axis]
    np.testing.assert_allclose(used,s,**eps)
    return axis, axis2, ds, np.asarray(real), np.asarray(t0), c,s,b,sys,plain,total,legacy


def saved_pseudo(rep, axis, replica, known, mask):
    index = pd.MultiIndex.from_tuples(axis)
    for suffix, take in (("pseudodata_table.csv",np.ones(len(axis),dtype=bool)),
                         ("training_pseudodata.csv",mask),("validation_pseudodata.csv",~mask)):
        (path,) = rep.glob("*"+suffix)
        df = pd.read_csv(path,sep="\t",index_col=[0,1,2])
        assert df.index.equals(index[take])
        np.testing.assert_allclose(df[f"replica {replica}"],known[take],atol=1e-14,rtol=1e-13)


def saved_group(run, replica, axis, legacy, study, real, target_cov):
    capture = run/f"capture-replica-{replica}"
    with np.load(capture/"fitting.npz") as w:
        fit = dict(w)
    assert int(fit["replica"])==replica
    group = str(fit["group"])
    mask = fit["training_mask"]
    np.testing.assert_array_equal(~mask,fit["validation_mask"])
    np.testing.assert_allclose(fit["experimental_data"],real,atol=1e-15,rtol=1e-14)
    tol = study["tolerances"]
    t = dict(rtol=tol["matrix_rel"],atol=tol["matrix_abs"])
    np.testing.assert_allclose(fit["covariance"],target_cov,**t)
    for precision,c in ((fit["true_precision"],target_cov),
                         (fit["training_precision"],target_cov[np.ix_(mask,mask)]),
                         (fit["validation_precision"],target_cov[np.ix_(~mask,~mask)])):
        np.testing.assert_allclose(precision @ c,np.eye(len(c)),rtol=1e-11,atol=1e-11)
    seed = int(np.random.RandomState(study["seeds"]["mcseed"]).randint(2**31,size=replica)[-1])
    seed += int(hashlib.sha256("-".join(legacy).encode()).hexdigest(),16)%10**8
    trvl_draws = 1 if study.get("same_trvl_per_replica", True) else replica
    trseed = int(np.random.RandomState(study["seeds"]["trvlseed"]).randint(2**31,size=trvl_draws)[-1])
    trseed += int(hashlib.sha256(group.encode()).hexdigest(),16)%10**8
    rng = np.random.default_rng(trseed)
    planned = []
    for dataset in dict.fromkeys(d for _,d,_ in axis):
        n = sum(d==dataset for _,d,_ in axis)
        local = np.arange(n)<int(.75*n)
        rng.shuffle(local)
        planned.extend(local)
    np.testing.assert_array_equal(mask,planned)
    actual = np.empty(len(real))
    actual[mask] = fit["training_target"]
    actual[~mask] = fit["validation_target"]
    files = sorted(capture.glob("sampling-*.npz"))
    assert files
    for path in files:
        with np.load(path) as snap:
            assert int(snap["seed"])==seed
            np.testing.assert_allclose(snap["covariance"],target_cov,**t)
            np.testing.assert_allclose(snap["factor"], np.linalg.cholesky(target_cov), **t)
            np.testing.assert_allclose(snap["target"],real,atol=1e-15,rtol=1e-14)
            np.testing.assert_allclose(snap["generated"],actual,atol=1e-13,rtol=1e-13)
            np.testing.assert_allclose(real+np.linalg.cholesky(target_cov)@np.random.default_rng(seed).normal(size=len(real)),
                                       actual,atol=1e-13,rtol=1e-13)
    return actual,mask,seed,len(files),group


def convolution(ds, pdf, axis, central):
    pieces=[]
    for dataset in ds:
        p=(central_predictions if central else predictions)(dataset,pdf)
        np.testing.assert_array_equal(p.index,[i for _,name,i in axis if name==dataset.name])
        pieces.append(p.to_numpy().T)
    result=np.concatenate(pieces,axis=1)
    return result[0] if central else result


def fit_audit(fit, ds, axis, legacy, real, study, covariance, directory, arrays):
    import gc
    import keras
    from n3fit.backends import set_initial_state

    name=fit.name
    card=YAML(typ="safe").load(fit/"filter.yml")
    set_initial_state(debug=card.get("debug",False),max_cores=1,double_precision=False)
    q0=ds[0].thspec.get_description()["Q0"]
    directory.mkdir()
    planned=study["replicas"]
    aliases=level0["fit_readbacks"](fit,directory,planned)
    post=fit/"postfit"
    mapping={int(p.name.rsplit("_",1)[1]):int(p.resolve().name.rsplit("_",1)[1])
             for p in sorted(post.glob("replica_*")) if p.is_symlink()}
    veto=json.loads((post/"veto_count.json").read_text())
    ordered=sorted(planned,key=lambda i:f"replica_{i}")
    assert list(mapping.values())==[r for r,ok in zip(ordered,veto["Total"],strict=True) if ok]
    pdf=API.pdf(pdf=name)
    released=convolution(ds,pdf,axis,False)
    assert released.shape==(len(mapping)+1,len(real))
    metrics,networks,evolved,targets,masks,sampling,seeds={},{},{},[],[],[],[]
    tol=study["tolerances"]
    for i in planned:
        record=fit/"nnfit"/f"replica_{i}"
        w=record/card["save"]
        native=json.loads((record/f"{name}.json").read_text())
        actual,m,seed,calls,group=saved_group(fit.parent,i,axis,legacy,study,real,covariance)
        saved_pseudo(record,[(group,d,j) for _,d,j in axis],i,actual,m)
        net=level0["load_network"](card,q0,i,w)
        before=convolution(ds,net,axis,True)
        after=convolution(ds,API.pdf(pdf=aliases[i]),axis,True)
        boundary=level0["check_boundary"](fit,net,lhapdf.mkPDF(aliases[i],0),q0,tol,i)
        scores=[chi2((before-actual)[m],covariance[np.ix_(m,m)])/m.sum(),
                chi2((before-actual)[~m],covariance[np.ix_(~m,~m)])/(~m).sum(),
                chi2(before-real,covariance)/len(real)]
        np.testing.assert_allclose(scores,[native[k] for k in ("erf_tr","erf_vl","chi2")],
                                   atol=tol["native_chi2_abs"],rtol=tol["native_chi2_rel"])
        public=next((j for j,r in mapping.items() if r==i),None)
        if public is not None:
            np.testing.assert_allclose(released[public],after,atol=2e-14,rtol=2e-14)
        bad=~np.isclose(after,before,atol=tol["grid_readback_abs"],rtol=tol["grid_readback_rel"])
        metrics[str(i)]={"native":native,"expected_scores":scores,"weights_sha256":sha256(w),
                    "weights_file":w.name,"boundary":boundary,"public_member":public,
                    "vetoes":[k for k,v in veto.items() if isinstance(v,list) and not v[ordered.index(i)]],
                    "captured_sampling_calls":calls,"native_training_group":group,"off_node_failures":[{
                        "dataset":d,"point_id":j,"delta":float(v)}
                        for (_,d,j),v,take in zip(axis,after-before,bad,strict=True) if take]}
        networks[i]=before
        evolved[i]=after
        targets.append(actual)
        masks.append(m)
        sampling.append(covariance)
        seeds.append(seed)
        central_predictions.cache_clear()
        keras.backend.clear_session()
        del net
        gc.collect()
    level0["close"](released[0],released[1:].mean(axis=0),tol,"grid_readback")
    outputs={"network":np.stack(list(networks.values())),"evolved":np.stack(list(evolved.values())),
             "postfit":released,"pseudodata":targets,"train_mask":masks,"sampling_covariance":sampling,
             "group_seed":seeds}
    arrays.update({name+"_"+k: v for k,v in outputs.items()})
    return {"members":metrics,"postfit_mapping":mapping,"veto":veto}, pdf


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("exp","theory","source","study","out"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    lhapdf.setVerbosity(0)
    study=json.loads(a.study.read_text())
    axis,axis2,ds,real,t0,c,s,b,sys,c0,c1,legacy=inputs(a.exp,a.theory,a.source,study)
    a.out.mkdir(exist_ok=False)
    arrays={"experimental":real,"t0_prediction":t0,"c_exp":c,"s_theory":s,"theory_factors":b,
            "native_fitting_covariance":[c0,c1],"point_id":[i for _,_,i in axis],
            "dataset":[d for _,d,_ in axis],"group":[g for g,_,_ in axis],
            "native_fitting_matrix_groups":[[g for g,_,_ in labels] for labels in (axis,axis2)],
            "named_experimental_names":list(sys),"named_experimental_factors":list(sys.values())}
    records, native_comp = {}, {}
    grp=DataGroupSpec(axis[0][0],ds)
    for fit,cov in zip((a.exp,a.theory),(c0,c1),strict=True):
        records[fit.name],pdf=fit_audit(fit,ds,axis,legacy,real,study,cov,a.out/fit.name,arrays)
        readback=arrays[fit.name+"_postfit"]
        native_comp[fit.name]=[]
        for eval_cov in (c,c+s):
            data=DataResult(grp,eval_cov,np.linalg.cholesky(eval_cov))
            native=abs_chi2_data((data, ThPredictionsResult(readback.T,pdf.stats_class)))
            native_central=float(native.central_result)/len(real)
            np.testing.assert_allclose(native_central,chi2(readback[0]-real,eval_cov)/len(real),rtol=1e-12,atol=1e-13)
            native_comp[fit.name].append(native_central)
    scores=[[chi2(x-real,v)/len(real) for v in (c,c+s)] for x in
            (t0,arrays[a.exp.name+"_postfit"][0],arrays[a.theory.name+"_postfit"][0])]
    np.testing.assert_array_equal(arrays[a.exp.name+"_group_seed"],arrays[a.theory.name+"_group_seed"])
    np.testing.assert_array_equal(arrays[a.exp.name+"_train_mask"],arrays[a.theory.name+"_train_mask"])
    delta=arrays[a.theory.name+"_postfit"][0]-arrays[a.exp.name+"_postfit"][0]
    result={"status":"passed","fits":records,"fixed_evaluation_per_point":scores,"native_comparison":native_comp,
            "centre_shift_whitened_rms":float(np.sqrt(chi2(delta,c)/len(real))),
            "deuteron_rank":int(np.linalg.matrix_rank(b)),"min_C_exp_eigenvalue":float(np.linalg.eigvalsh(c)[0]),
            "min_total_eigenvalue":float(np.linalg.eigvalsh(c+s)[0]),"toy":toy(),
            "c_eval":study["evaluation_covariance"],"center_prescription":study["center_prescription"]}
    np.savez_compressed(a.out/"arrays.npz",**arrays)
    (a.out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    with np.load(a.out/"arrays.npz") as out:
        print(json.dumps(verify(out,study,result),indent=2))


if __name__=="__main__":
    main()
