"""Record the actual matrices passed to n3fit training and pseudodata generation."""

import argparse
from functools import wraps
from pathlib import Path
import sys

import numpy as np


def capture(output):
    from n3fit.model_trainer import ModelTrainer
    from validphys import pseudodata

    make_replica = pseudodata.make_replica
    sqrt_covmat = pseudodata.sqrt_covmat
    model_init = ModelTrainer.__init__
    sample_calls = 0

    @wraps(make_replica)
    def sample(central_values_array, group_replica_mcseed, dataset_inputs_sampling_covmat,
               group_multiplicative_errors=None, group_positivity_mask=None,
               sep_mult=False, genrep=True, max_tries=int(1e6)):
        nonlocal sample_calls
        factors = []

        def saved_factor(cov):
            field = sqrt_covmat(cov)
            factors.append(field.copy())
            return field

        pseudodata.sqrt_covmat = saved_factor
        try:
            values = make_replica(central_values_array, group_replica_mcseed, dataset_inputs_sampling_covmat,
                                  group_multiplicative_errors, group_positivity_mask, sep_mult, genrep,
                                  max_tries)
        finally:
            pseudodata.sqrt_covmat = sqrt_covmat
        (factor,) = factors
        assert genrep and not sep_mult
        assert not (group_positivity_mask is not None and np.any(group_positivity_mask))
        with (output / f"sampling-{sample_calls:02d}.npz").open("xb") as f:
            np.savez_compressed(f, covariance=np.asarray(dataset_inputs_sampling_covmat), factor=factor,
                                target=central_values_array, generated=values, seed=group_replica_mcseed)
        sample_calls += 1
        return values

    @wraps(model_init)
    def init(trainer, *args, **kwargs):
        model_init(trainer, *args, **kwargs)
        (replica,) = trainer.replicas
        (group,), = trainer.exp_info
        with (output / "fitting.npz").open("xb") as f:
            np.savez_compressed(f, covariance=group["covmat"], true_precision=group["invcovmat_true"],
                                training_precision=group["invcovmat"], validation_precision=group["invcovmat_vl"],
                                training_mask=group["trmask"], validation_mask=group["vlmask"],
                                experimental_data=np.asarray(group["expdata_true"]).ravel(),
                                training_target=np.asarray(group["expdata"]).ravel(),
                                validation_target=np.asarray(group["expdata_vl"]).ravel(),
                                replica=replica, group=group["name"])

    pseudodata.make_replica = sample
    ModelTrainer.__init__ = init


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("native_args", nargs=argparse.REMAINDER)
    a = p.parse_args()
    a.output.mkdir(exist_ok=False)
    capture(a.output)
    from n3fit.scripts.n3fit_exec import main as native
    sys.argv = ["n3fit", *a.native_args[1:]]
    native()


if __name__ == "__main__":
    main()
