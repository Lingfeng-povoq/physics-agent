"""Run vp-setupfit with the installed inconsistent-closure class and capture Level 1."""

import argparse
from functools import wraps
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np


def install_import_alias():
    missing = "validphys.closuretest.inconsistent_closuretest.inconsistent_ct"
    try:
        import_module(missing)
    except ModuleNotFoundError as error:
        if error.name != missing or version("nnpdf") != "4.1.6":
            raise
        upstream = import_module("validphys.closuretest.inconsistent_ct")
        sys.modules[missing] = upstream
        print(f"NNPDF 4.1.6 import alias: {missing} -> {upstream.__file__}", flush=True)


def capture_outer(output):
    from validphys import pseudodata

    native = pseudodata.make_replica

    @wraps(native)
    def capture(central_values_array, group_replica_mcseed, dataset_inputs_sampling_covmat,
                group_multiplicative_errors=None, group_positivity_mask=None,
                sep_mult=False, genrep=True, max_tries=int(1e6)):
        if not genrep or sep_mult or (group_positivity_mask is not None and np.any(group_positivity_mask)):
            raise ValueError("Expected one Gaussian Level-1 draw on the physical HERA axis")
        l1 = native(central_values_array, group_replica_mcseed, dataset_inputs_sampling_covmat,
                    group_multiplicative_errors, group_positivity_mask, sep_mult, genrep, max_tries)
        with output.open("xb") as stream:
            np.savez_compressed(stream, t0=central_values_array, covariance=dataset_inputs_sampling_covmat,
                                l1=l1, seed=group_replica_mcseed)
        return l1

    pseudodata.make_replica = capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outer_capture", type=Path)
    parser.add_argument("native_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    install_import_alias()
    capture_outer(args.outer_capture)
    from n3fit.scripts.vp_setupfit import main as vp_setupfit
    sys.argv = ["vp-setupfit", *args.native_args[1:]]
    vp_setupfit()


if __name__ == "__main__":
    main()
