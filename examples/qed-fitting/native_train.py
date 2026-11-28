"""Record the loaded QED resource and actual native fitting/sampling inputs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys

import numpy as np


def capture_output(output, study, evidence):
    from n3fit import model_trainer
    from n3fit.backends import operations
    from validphys.loader import Loader
    from validphys.photon.compute import XGRID

    prior = Path(__file__).resolve().parents[1]/"theory-covariance/native_capture.py"
    runpy.run_path(str(prior))["capture"](output)
    native = model_trainer.Photon

    class BoundPhoton(native):
        def __init__(self, theoryid, lux_params, replicas, **kwargs):
            (replica,) = replicas
            name = theoryid.id
            if name != study["theoryid"] or lux_params["additional_errors"]:
                raise ValueError("Unexpected native photon settings")
            if kwargs.get("force_computation") or lux_params.get("compute_in_setupfit") or replica not in study["members"]:
                raise ValueError("Only the declared precomputed cache may be used during training")
            manifest = json.loads((evidence/f"photon-{replica}/identity.json").read_text())
            if lux_params["luxset"].name != study["luxset"]:
                raise ValueError("The trainer resolved an unexpected luxset")
            directory = Loader().check_photonQED(name,study["luxset"])
            source = directory/f"replica_{manifest['source_member']}.npz"
            actual_hash = sha256(source.read_bytes()).hexdigest()
            if actual_hash != manifest["cache"]["sha256"]:
                raise ValueError("Trainer photon file hash differs from the scoped FiatLux computation")
            super().__init__(theoryid,lux_params,replicas,**kwargs)
            with np.load(evidence/f"photon-{replica}/arrays.npz") as expected:
                np.testing.assert_array_equal(self.photon_qin[replica],expected["gamma_qin"])
                np.testing.assert_allclose(self.interpolator[0](XGRID),expected["xgamma_q0"],rtol=1e-12,atol=1e-12)
                np.testing.assert_allclose(self.integral,expected["p_gamma_native_q0"],rtol=1e-12,atol=1e-12)
            (output/"native-photon.json").write_text(json.dumps({
                "replica":replica,"luxset":study["luxset"],"source_member":manifest["source_member"],
                "cache_path":str(source),"cache_sha256":actual_hash,"native_photon_momentum":float(self.integral[0]),
                "training_float_dtype":str(operations.numpy_to_tensor(self.integral).dtype),
            },indent=2)+"\n")

    model_trainer.Photon = BoundPhoton


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output","study","photon_results"):
        parser.add_argument(key,type=Path)
    parser.add_argument("native_args",nargs=argparse.REMAINDER)
    args = parser.parse_args()
    args.output.mkdir()
    capture_output(args.output,json.loads(args.study.read_text()),args.photon_results)
    from n3fit.scripts.n3fit_exec import main as native
    sys.argv = ["n3fit",*args.native_args[1:]]
    native()


if __name__ == "__main__":
    main()
