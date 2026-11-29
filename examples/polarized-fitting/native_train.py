"""Call n3fit and save the inputs it actually uses, without changing the fit."""

import argparse
from functools import wraps
import json
from pathlib import Path
import sys

import numpy as np


def capture(output):
    from n3fit.layers.msr_normalization import MSR_Normalization
    from n3fit.layers.observable import Observable
    from n3fit.model_trainer import ModelTrainer
    from validphys import pseudodata

    make_replica = pseudodata.make_replica
    trainer_init = ModelTrainer.__init__
    normalization_init = MSR_Normalization.__init__
    observable_init = Observable.__init__
    sample_count = 0
    tsr_count = 0
    boundary_count = 0

    @wraps(make_replica)
    def sample(central_values_array, group_replica_mcseed, dataset_inputs_sampling_covmat,
               group_multiplicative_errors=None, group_positivity_mask=None,
               sep_mult=False, genrep=True, max_tries=int(1e6)):
        nonlocal sample_count
        factor = pseudodata.sqrt_covmat
        captured = []

        def observe_factor(covariance):
            result = factor(covariance)
            captured.append(result.copy())
            return result

        pseudodata.sqrt_covmat = observe_factor
        try:
            values = make_replica(
                central_values_array, group_replica_mcseed, dataset_inputs_sampling_covmat,
                group_multiplicative_errors, group_positivity_mask, sep_mult, genrep, max_tries,
            )
        finally:
            pseudodata.sqrt_covmat = factor
        if not genrep or sep_mult or group_multiplicative_errors is not None:
            raise ValueError("example requires the native joint Gaussian draw")
        (sqrt_covariance,) = captured
        np.savez_compressed(
            output / f"sampling-{sample_count:02d}.npz",
            target=central_values_array, seed=group_replica_mcseed,
            covariance=np.asarray(dataset_inputs_sampling_covmat), factor=sqrt_covariance,
            has_positivity_mask=group_positivity_mask is not None,
            positivity_mask=(group_positivity_mask if group_positivity_mask is not None
                             else np.zeros(len(values), dtype=bool)),
            generated=values,
        )
        sample_count += 1
        return values

    @wraps(trainer_init)
    def trainer(trainer, *args, **kwargs):
        trainer_init(trainer, *args, **kwargs)
        (replica,) = trainer.replicas
        (groups,) = trainer.exp_info
        for number, group in enumerate(groups):
            np.savez_compressed(
                output / f"fitting-{number:02d}.npz", replica=replica, group=group["name"],
                covariance=group["covmat"], true_precision=group["invcovmat_true"],
                training_precision=group["invcovmat"], validation_precision=group["invcovmat_vl"],
                training_mask=group["trmask"], validation_mask=group["vlmask"],
                experimental_data=np.asarray(group["expdata_true"]).ravel(),
                training_target=np.asarray(group["expdata"]).ravel(),
                validation_target=np.asarray(group["expdata_vl"]).ravel(),
            )

    @wraps(normalization_init)
    def normalization(self, mode="ALL", replica_seeds=None, **kwargs):
        nonlocal tsr_count
        normalization_init(self, mode, replica_seeds, **kwargs)
        if mode != "TSR":
            raise ValueError("expected the polarized TSR normalization")
        np.savez_compressed(output / f"tsr-{tsr_count:02d}.npz",
                            seed=replica_seeds, targets=np.asarray(self.tsr_factors))
        tsr_count += 1

    @wraps(observable_init)
    def observable(self, fktable_data, fktable_arr, dataset_name, boundary_condition=None,
                   operation_name="NULL", **kwargs):
        nonlocal boundary_count
        observable_init(self, fktable_data, fktable_arr, dataset_name, boundary_condition,
                        operation_name, **kwargs)
        for operand, (table, values) in enumerate(zip(fktable_data, self.boundary_pdf, strict=True)):
            for axis, value in enumerate(values):
                if value is None:
                    continue
                stem = output / f"boundary-{boundary_count:03d}"
                np.savez_compressed(stem.with_suffix(".npz"), tensor=np.asarray(value), x=table.xgrid)
                stem.with_suffix(".json").write_text(json.dumps({
                    "dataset": dataset_name, "operand": operand, "pdf_axis": axis,
                    "op": operation_name, "q0": table.Q0,
                    "convolution_types": list(table.convolution_types),
                    "pdf": boundary_condition["unpolarized_bc"].name,
                    "n_std": boundary_condition.get("n_std", 1) if self.is_pos_polarized() else 0,
                }, indent=2) + "\n")
                boundary_count += 1

    pseudodata.make_replica = sample
    ModelTrainer.__init__ = trainer
    MSR_Normalization.__init__ = normalization
    Observable.__init__ = observable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_dir", type=Path)
    parser.add_argument("native_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    args.capture_dir.mkdir()
    capture(args.capture_dir)
    from n3fit.scripts.n3fit_exec import main as n3fit

    sys.argv = ["n3fit", *args.native_args[1:]]
    n3fit()


if __name__ == "__main__":
    main()
