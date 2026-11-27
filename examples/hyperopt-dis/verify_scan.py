"""Independently recompute native k-fold losses and materialize the winning fit card."""

import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np


def flat_native(value):
    if isinstance(value, str):
        return np.fromstring(re.sub(r"[\[\],]", " ", value), sep=" ")
    return np.asarray(value, dtype=float).ravel()


def penalty(score):
    r"""The installed LossHyperopt default: 100 ELU(score-1.2; alpha=1e-10)."""
    z=score-1.2
    return 100*(z if z>0 else 1e-10*np.expm1(z))


def fold_record(config, folder, index, reference):
    with np.load(folder/f"fold-{index}.npz") as loaded:
        a=dict(loaded)
    if set(a)=={"prediction"}:
        # The portable evidence stores exactly shared axes and matrices only once.
        with np.load(folder.parent/f"shared-{index}.npz") as shared:
            a.update(dict(shared))
    n=json.loads((folder/f"fold-{index}.json").read_text())
    for key in ("dataset","point_id"):
        np.testing.assert_array_equal(a[key],reference[key])
    np.testing.assert_array_equal(a["real"],reference["experimental_data"])
    np.testing.assert_allclose(a["covariance"],reference["fitting_covariance"],rtol=1e-12,atol=1e-16)
    held=a["held"]
    train=a["train_mask"]
    val=a["validation_mask"]
    np.testing.assert_array_equal(held,np.isin(a["dataset"], n["partition"]["datasets"]))
    assert np.all(held.astype(int)+train.astype(int)+val.astype(int)==1)
    assert n["replica"]==config["scan_replica"]
    diff=a["prediction"]-a["real"]
    kept=~held
    # Native n3fit applies masks inside the quadratic form of the FULL
    # precision. This is the held block of that precision, not inv(C_held).
    held_score = diff[held] @ a["precision"][np.ix_(held,held)] @ diff[held] / held.sum()
    marginal_score = diff[held] @ np.linalg.solve(a["covariance"][np.ix_(held,held)],diff[held])/held.sum()
    raw_val = diff[a["base_validation"]] * kept[a["base_validation"]]
    val_score=raw_val @ a["validation_precision"] @ raw_val/n["native_stop"]["validation_divisor"]
    exp_score = diff[kept] @ np.linalg.solve(a["retained_data_centered_covariance"], diff[kept])/kept.sum()
    # Native loss_type="chi2" with one scan replica and no user ranking penalties.
    loss=val_score+max(held_score-2,0)
    t=dict(rtol=config["tolerances"]["fold_reconstruction_rel"],
           atol=config["tolerances"]["fold_reconstruction_abs"])
    np.testing.assert_allclose([held_score,val_score,loss],
        [n["native_held_chi2"][0],n["native_validation_chi2"][0],n["native_fold_loss"]],**t)
    assert not n["fold_penalties"]
    d=n["native_stop"]
    if d["stop"]>=d["epochs"]:
        stop_reason="epoch budget"
    elif d["positive"][0]=="POS_PASS" and d["stop"]>d["best"][0]:
        stop_reason="native early stop after best"
    else:
        stop_reason="native stop; consult scan log"
    return {"trial":n["trial"],"fold":index,"held_datasets":",".join(n["partition"]["datasets"]),
            "held_points":int(held.sum()),"train_points":int(train.sum()),"validation_points":int(val.sum()),
            "native_validation_divisor":d["validation_divisor"],"validation_chi2":float(val_score),
            "held_chi2":float(held_score),"held_chi2_using_marginal_covariance":float(marginal_score),
            "retained_data_centered_chi2":float(exp_score),"reconstructed_fold_loss":float(loss),
            "native_fold_loss":n["native_fold_loss"],"positivity":d["positive"][0],
            "best_epoch":d["best"][0],"stop_epoch":d["stop"],"stop_reason":stop_reason}


def table(path,rows):
    with path.open("x",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def evaluate(scan_card, config, tries, captures, reference, output):
    native=json.loads(tries.read_text())
    expected_folds=len(scan_card["kfold"]["partitions"])
    assert len(native)==config["scan_trials"]
    output.mkdir(exist_ok=False)
    trial_rows,fold_rows=[],[]
    choice_by_id={}
    for entry in sorted(native,key=lambda t:t["tid"]):
        tid=entry["tid"]
        folder=captures/f"trial-{tid:02d}"
        candidate=json.loads((folder/"inputs.json").read_text())["parameters"]
        assert candidate in scan_card["hyperscan_config"]["parameters"]
        decoded=entry["misc"]["space_vals"]["parameters"]
        assert decoded==candidate,(tid,decoded,candidate)
        choice_by_id[tid]=candidate
        state=entry["result"]
        complete=len(list(folder.glob("fold-*.json")))
        assert complete<=expected_folds
        for j in range(complete):
            assert (folder/f"fold-{j}.npz").is_file()
        folds=[fold_record(config,folder,j,reference) for j in range(complete)]
        fold_rows.extend(folds)
        native_loss=float(state["loss"]) if state.get("loss") is not None else None
        eligible=(state["status"]=="ok" and complete==expected_folds and native_loss is not None
                  and np.isfinite(native_loss))
        loss=term=None
        if eligible:
            native_held=flat_native(state["kfold_meta"]["experimental_losses"])
            native_trvl=flat_native(state["kfold_meta"]["trvl_losses_chi2exp"])
            epsilon=dict(rtol=config["tolerances"]["fold_reconstruction_rel"],
                         atol=config["tolerances"]["fold_reconstruction_abs"])
            np.testing.assert_allclose([f["held_chi2"] for f in folds],native_held,**epsilon)
            retained=[f["retained_data_centered_chi2"] for f in folds]
            np.testing.assert_allclose(retained,native_trvl,**epsilon)
            term=float(penalty(float(np.mean(retained))))
            loss=float(np.mean([f["reconstructed_fold_loss"] for f in folds])+term)
            np.testing.assert_allclose(loss,native_loss,**epsilon)
        trial_rows.append({"trial":tid,"status":state["status"],"folds_recorded":complete,
                           "eligible":bool(eligible),"nodes":str(candidate["nodes_per_layer"]),
                           "learning_rate":candidate["optimizer"]["learning_rate"],
                           "native_loss":native_loss,"reconstructed_loss":loss,
                           "reconstructed_global_penalty":term})
    winner=min((t for t in trial_rows if t["eligible"]),key=lambda t:(t["native_loss"],t["trial"]))
    fit={k:v for k,v in scan_card.items() if k not in ("kfold","hyperscan_config")}
    fit.update(config["final_seeds"])
    fit.update(description="HERA real-data replicas with native hyperopt-selected settings",
               genrep=True, parameters=choice_by_id[winner["trial"]])
    table(output/"trials.csv",trial_rows)
    table(output/"folds.csv",fold_rows)
    report={"selected":winner,"selection_rule":config["selection_rule"],"all_trials":len(trial_rows),
            "eligible_trials":sum(t["eligible"] for t in trial_rows),
            "distinct_parameter_choices_tested":len({(t["nodes"],t["learning_rate"]) for t in trial_rows}),
            "selected_parameters":fit["parameters"]}
    (output/"selection.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    # JSON is accepted as a YAML runcard by reportengine. This keeps the
    # verifier dependency-free apart from NumPy for its calculation.
    (output/"selected.yml").write_text(json.dumps(fit,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for item in ("scan_card","study","tries","captures","reference","output"):
        p.add_argument(item,type=Path)
    a=p.parse_args()
    if a.scan_card.suffix==".json":
        card=json.loads(a.scan_card.read_text())
    else:
        from ruamel.yaml import YAML
        card=YAML(typ="safe").load(a.scan_card)
    with np.load(a.reference) as reference:
        evaluate(card,json.loads(a.study.read_text()),a.tries,a.captures,reference,a.output)


if __name__=="__main__":
    main()
