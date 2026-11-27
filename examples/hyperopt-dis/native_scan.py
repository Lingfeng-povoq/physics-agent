"""Run native n3fit hyperopt and capture its restored fold predictions and masks."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def record_native_folds(out):
    from n3fit.hyper_optimization import hyper_scan
    from n3fit.hyper_optimization.rewards import HyperLoss
    from n3fit.model_trainer import ModelTrainer
    from n3fit.stopping import FitState
    from validphys.convolution import central_predictions, predictions
    from validphys.covmats import dataset_inputs_covmat_from_systematics

    run_trial = hyper_scan._run_trial_in_subprocess
    build = ModelTrainer._model_generation
    train = ModelTrainer._train_and_fit
    compute = HyperLoss.compute_loss
    active = {"trial": -1}

    def capture_trial(objective, params):
        active["trial"] += 1
        path = out/f"trial-{active['trial']:02d}"
        path.mkdir()
        (path/"inputs.json").write_text(json.dumps(params,indent=2)+"\n")
        return run_trial(objective,params)

    def capture_model(self, xinput, pdf_model, partition=None, partition_idx=0):
        # N3PDF instances in successive folds share the native tuple key.
        # Clear convolution caches at that boundary, leaving the loss intact.
        central_predictions.cache_clear()
        predictions.cache_clear()
        active.update(trainer=self, partition=partition, fold=partition_idx)
        return build(self,xinput,pdf_model,partition,partition_idx)

    def capture_stop(self, training_model, stopping_object, epochs=100):
        result=train(self,training_model,stopping_object,epochs=epochs)
        active["stopping"]={
            "epochs":epochs,"stop":stopping_object.stop_epoch,
            "best":list(map(int,stopping_object.e_best_chi2)),
            "positive":list(stopping_object.positivity_status),
            "validation_divisor":sum(np.asarray(n).sum().item() for n in FitState.vl_ndata.values()),
        }
        return result

    def capture_loss(self, penalties, validation_loss, experimental_loss, pdf_object, experimental_data, fold_idx=0):
        native=compute(self,penalties,validation_loss,experimental_loss,pdf_object,experimental_data,fold_idx)
        trainer=active["trainer"]
        assert fold_idx==active["fold"] and len(trainer.replicas)==1 and len(trainer.exp_info[0])==1
        exp=trainer.exp_info[0][0]
        datasets=[ds for group in trainer.experiments_data for ds in group.datasets]
        point_id, names, prediction, common=[],[],[],[]
        for ds in datasets:
            frame=central_predictions.__wrapped__(ds,pdf_object)
            np.testing.assert_array_equal(frame.index,ds.cuts.load())
            point_id.extend(frame.index.tolist())
            names.extend([ds.name]*len(frame))
            prediction.extend(frame.iloc[:,0].tolist())
            common.append(ds.load_commondata())
        h=np.asarray(exp["folds"]["experimental"][fold_idx])
        tr=np.asarray(exp["trmask"])
        vl=np.asarray(exp["vlmask"])
        ids=[i for i,d in enumerate(datasets) if d.name not in active["partition"]["datasets"]]
        retained_cov=dataset_inputs_covmat_from_systematics([common[i] for i in ids],use_weights_in_covmat=False)
        path=out/f"trial-{active['trial']:02d}"
        base=path/f"fold-{fold_idx}"
        np.savez_compressed(base.with_suffix(".npz"),point_id=point_id,dataset=names,prediction=prediction,
            real=np.asarray(exp["expdata_true"]).ravel(),covariance=exp["covmat"],precision=exp["invcovmat_true"],
            base_train=tr,base_validation=vl,held=h,
            train_mask=(~h)&tr,validation_mask=(~h)&vl,validation_precision=exp["invcovmat_vl"],
            retained_data_centered_covariance=retained_cov)
        penalty_record={k:np.asarray(v).tolist() for k,v in penalties.items()}
        results={"trial":active["trial"],"fold":fold_idx,"replica":int(trainer.replicas[0]),
                 "partition":active["partition"],"native_stop":active["stopping"],
                 "native_held_chi2":np.asarray(experimental_loss).tolist(),
                 "native_validation_chi2":np.asarray(validation_loss).tolist(),
                 "native_fold_loss":float(native),"fold_penalties":penalty_record}
        base.with_suffix(".json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
        return native

    hyper_scan._run_trial_in_subprocess=capture_trial
    ModelTrainer._model_generation=capture_model
    ModelTrainer._train_and_fit=capture_stop
    HyperLoss.compute_loss=capture_loss


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("card",type=Path)
    parser.add_argument("fit",type=Path)
    parser.add_argument("capture",type=Path)
    parser.add_argument("--trials",type=int,required=True)
    parser.add_argument("--replica",type=int,required=True)
    args=parser.parse_args()
    assert (args.fit/"md5").is_file()
    args.capture.mkdir(exist_ok=False)
    record_native_folds(args.capture)
    from n3fit.scripts.n3fit_exec import main as n3fit
    sys.argv=["n3fit","--no-net","--hyperopt",str(args.trials),"-o",str(args.fit),
              str(args.card),str(args.replica)]
    n3fit()


if __name__=="__main__":
    main()
