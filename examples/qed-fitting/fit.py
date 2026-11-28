"""Launch the fixed NNLO QED fit through the existing native fit stages."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from physics_agent.tools.pdf_fitting import NativeFit


def workflow(stage, root, study_file, card, worker, photon_results, pdfsets):
    study = json.loads(study_file.read_text())
    wrapper = Path(__file__).with_name("native_train.py").resolve(strict=True)

    def launcher(argv, *, cwd, env, log):
        actual = argv
        if argv[0] == "n3fit":
            member = int(argv[-1])
            actual = [sys.executable,str(wrapper),str(cwd/f"capture-replica-{member}"),str(study_file),
                      str(photon_results),"--",*argv[1:]]
        log.with_suffix(".command.json").write_text(json.dumps(list(map(str,actual)),indent=2)+"\n")
        limits = study["resources"]
        return subprocess.run([sys.executable,str(worker),"--rss-kib",str(limits["rss_kib"]),
                               "--as-kib",str(limits["as_kib"]),"--log",str(log),
                               "--result",str(log.with_suffix(".resources.json")),"--",*map(str,actual)],
                              cwd=cwd,env=env,check=False).returncode

    if stage == "prepare":
        for member in study["members"]:
            if not (photon_results/f"photon-{member}/identity.json").is_file():
                raise ValueError(f"Prerequisite FiatLux member {member} was not verified")
        NativeFit.create(root,card,study["name"],launcher=launcher).prepare()
        return
    fit = NativeFit(root,launcher=launcher)
    if stage == "train":
        for member in study["members"]:
            receipt = fit.root/f"train-{member}.json"
            if receipt.is_file():
                fit._require(f"train-{member}")
            else:
                fit.train(member)
            photon_file = fit.root/f"capture-replica-{member}/native-photon.json"
            if not photon_file.is_file() or json.loads(photon_file.read_text())["replica"] != member:
                raise ValueError(f"Missing native photon evidence for replica {member}")
            if member == study["members"][0]:
                capture = photon_file.parent
                with np.load(photon_results/"preflight"/"pretrain.npz") as expected, np.load(capture/"fitting.npz") as actual:
                    limits = study["tolerances"]
                    tol = dict(atol=limits["matrix_atol"],rtol=limits["matrix_rtol"])
                    np.testing.assert_allclose(actual["covariance"],expected["fitting_covariance"],**tol)
                    np.testing.assert_array_equal(actual["training_mask"],expected["training_mask"][0])
                    (record,*_) = sorted(capture.glob("sampling-*.npz"))
                    with np.load(record) as sampled:
                        np.testing.assert_allclose(sampled["covariance"],expected["fitting_covariance"],**tol)
                        np.testing.assert_allclose(sampled["generated"],expected["expected_pseudodata"][0],
                                                   atol=1e-13,rtol=1e-13)
                print("Initial planned member passed the real-input smoke check",flush=True)
            print(f"Native train {member} completed with the pinned photon",flush=True)
    else:
        fit.evolve(study["members"])
        fit.postfit(**study["postfit"])
        (pdfsets/fit.output.name).symlink_to(fit.output/"postfit"/fit.output.name,target_is_directory=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","train","publish"))
    for key in ("root","study","card","worker","photon_results","pdfsets"):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    workflow(args.stage,args.root.resolve(),args.study.resolve(),args.card.resolve(),args.worker.resolve(),
             args.photon_results.resolve(),args.pdfsets.resolve())
