"""Offline replay from labelled original CommonData and captured native arrays."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from error_model import check_export, components, joint, read


def draw(centre, matrix, seed):
    return centre + cholesky(matrix,lower=True) @ np.random.default_rng(seed).normal(size=len(centre))


def q(residual, matrix):
    white = solve_triangular(cholesky(matrix,lower=True),residual.T,lower=True)
    return (white*white).sum(axis=0)/len(matrix)


def maxdiff(left,right):
    return float(np.max(np.abs(left-right)))


def remake_input(root, study, static):
    ids, names, t0, l1 = [static[k] for k in ("point_ids","dataset","t0","l1")]
    parts = []
    for dataset in study["datasets"]:
        source = root/"inputs"/"preflight"/"raw"/dataset
        mask = names == dataset
        parts.append(components(source/"data.yml",source/"errors.yml",ids[mask],t0[mask],dataset,study["selector"]))
    cgen, columns, labels = joint(parts,1.0)
    limits = study["tolerances"]
    tol = dict(atol=limits["matrix_atol"],rtol=limits["matrix_rtol"])
    np.testing.assert_allclose(cgen,static["covariance_gen"],**tol)
    np.testing.assert_array_equal(labels,static["source_names"])
    np.testing.assert_allclose(columns,static["source_modes"],**tol)
    regenerated = draw(t0,cgen,study["filterseed"])
    np.testing.assert_allclose(l1,regenerated,atol=limits["pseudodata_atol"],rtol=0)
    matrices, native_outer_difference = {}, 0.0
    for arm in ("control","underestimated","identity"):
        scale = study["lambda"].get(arm,1.)
        config = root/"inputs"/"filter"/arm
        with np.load(config/"outer.npz") as native:
            np.testing.assert_array_equal(native["t0"],t0)
            np.testing.assert_array_equal(native["l1"],l1)
            np.testing.assert_allclose(native["covariance"],cgen,**tol)
            np.testing.assert_equal(native["seed"],study["filterseed"])
            native_outer_difference = max(native_outer_difference,maxdiff(native["covariance"],cgen))
        for part,dataset in zip(parts,study["datasets"],strict=True):
            folder = config/dataset
            mask = names==dataset
            local_ids = ids[mask]
            np.testing.assert_array_equal(np.loadtxt(folder/f"FKMASK_{dataset}.dat",dtype=int),local_ids)
            np.testing.assert_array_equal(np.array(read(folder/f"filtered_data_{dataset}.yaml")["data_central"])[local_ids],l1[mask])
            check_export(part,folder/f"filtered_uncertainties_{dataset}.yaml",local_ids,l1[mask],scale)
        cov, modes, _ = joint(parts,scale)
        np.testing.assert_allclose(modes,static[f"{arm}_modes"],**tol)
        for kind in ("sampling","fitting"):
            np.testing.assert_allclose(cov,static[f"{arm}_{kind}"],**tol)
        matrices[arm] = cov
    cut = study["expected_counts"][0]
    truth, under = matrices["control"],matrices["underestimated"]
    b_unselected = columns.copy()
    selected = {label for _,label in parts[1][5]}
    take = [i for i,label in enumerate(labels) if label in selected]
    b_unselected[cut:,take] = 0
    block = columns[:cut,take] @ columns[cut:,take].T
    unscaled_cross = b_unselected[:cut] @ b_unselected[cut:].T
    scale = study["lambda"]["underestimated"]
    np.testing.assert_allclose(under[:cut,cut:],unscaled_cross+scale*block,**tol)
    np.testing.assert_allclose(under[:cut,:cut],truth[:cut,:cut],**tol)
    # Source-separable check also handles mixed retained and scaled sources.
    reference_plus = columns[cut:]
    b_plus_native = static["underestimated_modes"][cut:]
    expected_plus = reference_plus.copy()
    expected_plus[:,take] *= scale
    np.testing.assert_allclose(b_plus_native,expected_plus,**tol)
    eig = {name: np.linalg.eigvalsh(c) for name,c in {"generating":cgen,**matrices}.items()}
    if any(vals[0] <= 0 for vals in eig.values()):
        raise ValueError("A participating covariance is not positive definite")
    return matrices, regenerated, {
       "selected_sources":len(take),
       "active_shared_selected_sources":int(np.count_nonzero(
           np.any(columns[:cut,take]!=0,axis=0) & np.any(columns[cut:,take]!=0,axis=0))),
       "cross_block_max_abs_unscaled_piece":float(np.max(np.abs(unscaled_cross))),
       "cross_block_max_abs_delta":maxdiff(under[:cut,cut:],truth[:cut,cut:]),
       "eplus_max_abs_delta":maxdiff(under[cut:,cut:],truth[cut:,cut:]),
       "eplus_std_median_ratio":float(np.median(np.sqrt(np.diag(under)[cut:]/np.diag(truth)[cut:]))),
       "covariance_native_max_abs_difference":native_outer_difference,
       "level1_max_error":maxdiff(l1,regenerated),
       "spectrum":{name:{"min":float(v[0]),"max":float(v[-1])} for name,v in eig.items()},
    },eig


def check_native_artifacts(root, arm, study, report, data):
    dest = root/"native"/arm
    name = study["names"][arm]
    post = dest/"postfit"/name
    info = read(post/f"{name}.info")
    members = data["postfit_origins"]
    if info["NumMembers"] != len(members)+1 or info["ErrorType"] != "replicas":
        raise ValueError("Archived public ensemble disagrees with the native selection")
    with (post/f"{name}_0000.dat").open() as stream:
        if next(stream).strip() != "PdfType: central":
            raise ValueError("Archived LHAPDF member 0 is not marked central")
    for index,origin in enumerate(members,1):
        with (post/f"{name}_{index:04d}.dat").open() as stream:
            if next(stream).strip() != "PdfType: replica" or next(stream).strip() != f"FromMCReplica: {origin}":
                raise ValueError("Archived LHAPDF replica disagrees with postfit mapping")
    expected_axis = [(report["group"],str(d),int(i)) for d,i in zip(data["dataset"],data["point_ids"],strict=True)]
    for pos,replica in enumerate(study["replicas"]):
        rep = dest/"nnfit"/f"replica_{replica}"
        weight = rep/"weights.weights.h5"
        if sha256(weight.read_bytes()).hexdigest() != report["members"][str(replica)]["weights_sha256"]:
            raise ValueError(f"Archived training weight differs for {arm}/{replica}")
        native_record = json.loads((rep/f"{name}.json").read_text())
        if native_record != report["members"][str(replica)]["native"]:
            raise ValueError(f"Archived native fit record differs for {arm}/{replica}")
        mask = data["masks"][pos]
        for suffix,select in (("pseudodata_table.csv",np.ones(len(mask),dtype=bool)),
                              ("training_pseudodata.csv",mask),("validation_pseudodata.csv",~mask)):
            (path,) = rep.glob("*"+suffix)
            with path.open(newline="") as stream:
                rows = list(csv.DictReader(stream,delimiter="\t"))
            axis=[(row["group"],row["dataset"],int(row["id"])) for row in rows]
            if axis!=[key for key,keep in zip(expected_axis,select,strict=True) if keep]:
                raise ValueError(f"Archived {suffix} uses a different point axis for {arm}/{replica}")
            record=[float(row[f"replica {replica}"]) for row in rows]
            np.testing.assert_allclose(record,data["pseudodata"][pos,select],atol=1e-14,rtol=1e-13)


def check_fit(root, study, arm, static, c_expected, perm):
    report = json.loads((root/"results"/arm/"analysis.json").read_text())
    with np.load(root/"results"/arm/"arrays.npz") as raw:
        data = dict(raw)
    check_native_artifacts(root,arm,study,report,data)
    tol = study["tolerances"]
    opts = dict(rtol=tol["matrix_rtol"],atol=tol["matrix_atol"])
    for key in ("dataset","point_ids","t0","l1","covariance_gen"):
        np.testing.assert_array_equal(data[key],static[key])
    for name in ("actual_sampling","actual_fitting"):
        np.testing.assert_allclose(data[name],c_expected,**opts)
    native, c_fit, c_ref = data["pseudodata"],data["actual_fitting"],data["covariance_gen"]
    l1,t0 = data["l1"],data["t0"]
    planned, accepted = study["replicas"],data["postfit_origins"].tolist()
    np.testing.assert_array_equal(data["replicas"],planned)
    source_seed = int(sha256("-".join(report["legacy_names"]).encode()).hexdigest(),16)%10**8
    seeds = np.random.RandomState(study["seeds"]["mcseed"]).randint(2**31,size=len(planned))+source_seed
    np.testing.assert_array_equal(data["group_seeds"],seeds)
    card = read(root/"inputs"/"filter"/arm/"native-card.yml")
    split_seed = np.random.RandomState(study["seeds"]["trvlseed"]).randint(2**31,size=len(planned))
    if card["same_trvl_per_replica"]:
        split_seed[:] = split_seed[0]
    split_seed += int(sha256(report["group"].encode()).hexdigest(),16)%10**8
    masks = []
    for seed in split_seed:
        rng = np.random.default_rng(int(seed))
        portions = []
        for n in study["expected_counts"]:
            section = np.arange(n)<int(.75*n)
            rng.shuffle(section)
            portions.append(section)
        masks.append(np.concatenate(portions))
    np.testing.assert_array_equal(data["masks"],masks)
    rec = np.stack([draw(l1,c_expected,int(seed)) for seed in seeds])
    np.testing.assert_allclose(native,rec,rtol=0,atol=tol["pseudodata_atol"])
    net = data["network"]
    residual = net - native
    loss_values = np.array([
        [q(prediction[target],c_fit[np.ix_(target,target)]),
         q(prediction[~target],c_fit[np.ix_(~target,~target)]),
         q(net[i]-l1,c_fit)]
        for i,(prediction,target) in enumerate(zip(residual,masks,strict=True))
    ])
    mask = masks[0]
    np.testing.assert_allclose(data["native_losses"],loss_values,atol=tol["loss_atol"],rtol=tol["loss_rtol"])
    for key,subset in (("training",mask),("validation",~mask),("true",np.ones(len(mask),dtype=bool))):
        actual = data[f"{key}_precision"]@c_fit[np.ix_(subset,subset)]
        np.testing.assert_allclose(actual,np.eye(subset.sum()),rtol=1e-11,atol=1e-11)

    check = {"group_seeds":seeds.tolist(),"group_split_seeds":split_seed.tolist(),"train_points":int(mask.sum()),"validation_points":int((~mask).sum()),
             "level2_max_error":maxdiff(rec,native),"restored_weight_loss_max_abs":maxdiff(data["native_losses"],loss_values),
             "sampling_vs_fitting_max_abs":maxdiff(data["actual_sampling"],c_fit),
             "postfit_members":accepted,"collections":{}}
    for label, members in (("all",planned),("postfit",accepted)):
        if len(members)<2:
            raise ValueError(f"{arm}: fewer than two {label} error replicas")
        values = net[[planned.index(i) for i in members]]
        mean = values.mean(axis=0)
        centred = values-mean
        covariance = centred.T@centred/(len(members)-1)
        central = q(mean-l1,c_ref)
        law = q(t0-l1,c_ref)
        variance = q(centred,c_ref).mean()
        scores = dict(bias=q(mean-t0,c_ref),variance=variance,delta_chi2=central-law,
                      chi2_mean_vs_level1=central,chi2_law_vs_level1=law)
        absolute = tol["diagnostics_atol"]
        np.testing.assert_allclose(data[label+"_sample_covariance"],covariance,rtol=1e-10,atol=absolute)
        np.testing.assert_allclose(data[label+"_sample_stddev"],np.sqrt(np.diag(covariance)),rtol=1e-10,atol=absolute)
        for key,val in scores.items():
            np.testing.assert_allclose(val,report["scores"][label][key],rtol=0,atol=absolute)
        np.testing.assert_allclose(q(values-l1,c_ref),data[label+"_chi2_members_vs_level1"],rtol=0,atol=absolute)
        np.testing.assert_allclose(q(values-l1,c_ref).mean(),central+variance,rtol=0,atol=absolute)
        permuted = c_ref[np.ix_(perm,perm)]
        changes = (q((mean-l1)[perm],permuted)-central,q((mean-t0)[perm],permuted)-scores["bias"],
                   q(centred[:,perm],permuted).mean()-variance)
        np.testing.assert_allclose(changes,0.,rtol=0,atol=absolute)
        check["collections"][label] = {
            **{key:float(val) for key,val in scores.items()},"members":len(members),
            "point_permutation_max_abs":float(np.max(np.abs(changes))),
            "sample_spread_median":float(np.median(np.sqrt(np.diag(covariance)))),
            "finite_covariance_rank":int(np.linalg.matrix_rank(covariance,hermitian=True)),
        }
    return check, data, rec


def run(root, study, output):
    with np.load(root/"inputs"/"preflight"/"pretrain.npz") as raw:
        static = dict(raw)
    covs, l1_replay, summary, eig = remake_input(root,study,static)
    with np.load(root/"inputs"/"filter"/"control"/"outer.npz") as outer:
        static["covariance_gen"] = outer["covariance"]
    perm = np.random.default_rng(study["permutation_seed"]).permutation(len(l1_replay))
    result, data, replays = {}, {}, {}
    for arm in study["names"]:
        result[arm],data[arm],replays[arm] = check_fit(root,study,arm,static,covs[arm],perm)
    p, m = (data[arm] for arm in ("control","underestimated"))
    np.testing.assert_array_equal(p["masks"],m["masks"])
    np.testing.assert_array_equal(p["group_seeds"],m["group_seeds"])
    if np.array_equal(p["pseudodata"],m["pseudodata"]):
        raise ValueError("Paired Level-2 vectors did not respond to the changed covariance")
    summary["training"] = result
    summary["level2_max_abs_pair_change"] = maxdiff(p["pseudodata"],m["pseudodata"])
    summary["level2_pair_change_by_dataset"] = {
        name:maxdiff(p["pseudodata"][:,static["dataset"]==name],m["pseudodata"][:,static["dataset"]==name])
        for name in study["datasets"]
    }
    summary["matrix_comparison"] = {
        "control_sampling_vs_generation":maxdiff(p["actual_sampling"],static["covariance_gen"]),
        "control_fitting_vs_generation":maxdiff(p["actual_fitting"],static["covariance_gen"]),
        "underestimated_fitting_vs_generation":maxdiff(m["actual_fitting"],static["covariance_gen"]),
        "control_setup_table_vs_fitting":maxdiff(p["setup_fitting"],p["actual_fitting"]),
        "underestimated_setup_table_vs_fitting":maxdiff(m["setup_fitting"],m["actual_fitting"]),
    }
    summary["point_count"] = len(l1_replay)
    summary["untruncated_draws"] = {
        "negative_L1_points":int((static["l1"]<0).sum()),
        "negative_L2_points":{arm:int((arr["pseudodata"]<0).sum()) for arm,arr in data.items()},
    }
    summary["by_dataset"] = {}
    for name in study["datasets"]:
        use = static["dataset"] == name
        cp, cm = p["postfit_mean"][use], m["postfit_mean"][use]
        sp, sm = p["postfit_sample_stddev"][use],m["postfit_sample_stddev"][use]
        summary["by_dataset"][name] = {
            "points":int(use.sum()), "rms_central_difference":float(np.sqrt(np.mean((cp-cm)**2))),
            "control_median_sd":float(np.median(sp)),"underestimated_median_sd":float(np.median(sm)),
            "n_points_where_spread_increased":int((sm>sp).sum()),
        }
    summary["common_evaluation_per_point"] = {
       name:{label:float(q(centre-static["l1"],cov)) for label,cov in
             (("C_gen",static["covariance_gen"]),("C_fit_control",p["actual_fitting"]),
              ("C_fit_underestimated",m["actual_fitting"]))}
       for name,centre in (("T0",static["t0"]),("control_mean",p["postfit_mean"]),("underestimated_mean",m["postfit_mean"]))
    }
    output.mkdir(parents=True)
    (output/"checks.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(output/"reconstructed.npz",level1=l1_replay,**{f"{k}_level2":v for k,v in replays.items()},
                        **{f"{k}_spectrum":v for k,v in eig.items()})
    print(f"Replayed 1 outer draw and {sum(len(a) for a in replays.values())} inner draws on {summary['point_count']} points")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","study","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    run(args.root,json.loads(args.study.read_text()),args.output)
