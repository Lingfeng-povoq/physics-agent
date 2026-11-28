"""Run the frozen replica list through native n3fit, EKO and postfit, serially."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def finished(path):
    return path.is_file() and json.loads(path.read_text())["exit_status"] == 0


def bounded(worker, logs, label, args, required):
    log = logs / f"{label}.log"
    receipt = logs / f"{label}.resources.json"
    if finished(receipt):
        if not all(path.is_file() and path.stat().st_size for path in required):
            raise ValueError(f"Incomplete outputs for {label} despite a successful exit")
        return
    if receipt.exists() or log.exists() or any(path.exists() for path in required):
        raise FileExistsError(f"Preserved incomplete stage {label}")
    print(f"starting {label}", flush=True)
    subprocess.run([sys.executable, str(worker), "--rss-kib","2097152", "--as-kib","4194304",
                    "--log",str(log),"--result",str(receipt),"--", *map(str,args)],check=True)
    if not finished(receipt) or not all(path.is_file() and path.stat().st_size for path in required):
        raise RuntimeError(f"Missing result for {label}")


def smoke(work, study, preflight):
    fit = work / study["names"]["underestimated"]
    capture = fit / "capture-replica-1"
    with np.load(preflight) as setup, np.load(capture / "fitting.npz") as trainer:
        opts = study["tolerances"]
        close = dict(rtol=opts["matrix_rtol"], atol=opts["matrix_atol"])
        np.testing.assert_allclose(trainer["covariance"], setup["underestimated_fitting"], **close)
        np.testing.assert_array_equal(trainer["experimental_data"], setup["l1"])
        runs = sorted(capture.glob("sampling-*.npz"))
        if not runs:
            raise ValueError("No native Level-2 capture during the smoke member")
        for run in runs:
            with np.load(run) as actual:
                np.testing.assert_allclose(actual["covariance"], setup["underestimated_sampling"], **close)
                np.testing.assert_array_equal(actual["target"], setup["l1"])
                exact = actual["target"] + np.linalg.cholesky(actual["covariance"]) @ (
                    np.random.default_rng(int(actual["seed"])).normal(size=len(setup["l1"]))
                )
                np.testing.assert_allclose(actual["generated"], exact, rtol=0, atol=opts["pseudodata_atol"])
                np.testing.assert_array_equal(actual["generated"][trainer["training_mask"]],
                                              trainer["training_target"])
    print("First planned underestimated member passed the native smoke checks", flush=True)


def production(work, study, preflight, worker, logs, pdfsets):
    capture = Path(__file__).resolve().parents[1] / "theory-covariance" / "native_capture.py"
    replicas = study["replicas"]
    with (work / ".dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        smoke(work, study, preflight)
        for arm, name in study["names"].items():
            fit = work / name
            exports = []
            for member in replicas:
                rep = fit / "nnfit" / f"replica_{member}"
                captures = fit / f"capture-replica-{member}"
                export = rep / f"{name}.exportgrid"
                bounded(worker,logs,f"{arm}-train-{member:02d}",
                        [sys.executable,capture,captures,"--","--no-net","-o",fit,fit/"filter.yml",member],
                        [rep/f"{name}.json",export,rep/"weights.weights.h5",captures/"fitting.npz"])
                exports.append(export)
            if set(exports) != set((fit/"nnfit").glob(f"replica_*/{name}.exportgrid")):
                raise ValueError("Native EKO would read a different set of replicas")
            bounded(worker,logs,f"{arm}-evolve",["evolven3fit","--no-net","evolve",fit],
                    [p.with_suffix(".dat") for p in exports])
            bounds = study["postfit"]
            post = fit / "postfit"
            bounded(worker,logs,f"{arm}-postfit",["postfit","--at-least-nrep",
                      "--chi2-threshold",bounds["chi2_nsigma"],"--arclength-threshold",bounds["arclength_nsigma"],
                      "--integrability-threshold",bounds["integrability"],bounds["minimum"],fit],
                    [post/"veto_count.json",post/name/f"{name}_0000.dat",post/name/f"{name}.info"])
            target = (post/name).resolve()
            dest = pdfsets/name
            if not dest.exists():
                dest.symlink_to(target, target_is_directory=True)
            if dest.resolve() != target:
                raise ValueError("Existing LHAPDF set points away from the adopted native postfit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work","study","preflight","worker","logs","pdfsets"):
        parser.add_argument(name,type=Path)
    a = parser.parse_args()
    production(a.work,json.loads(a.study.read_text()),a.preflight,a.worker,a.logs,a.pdfsets)
