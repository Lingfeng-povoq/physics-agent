"""Reuse the native real-data covariance/split preflight and verify FK identities."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from pineappl.grid import Grid


def run(fit, study, output):
    prior = Path(__file__).resolve().parents[1]/"fit-iteration-dis/preflight.py"
    helper = runpy.run_path(str(prior))
    helper["record_fit"](fit,study,output)
    card = helper["yaml"](fit/"filter.yml")
    datasets = helper["datasets_for"](card)
    result = []
    for ds in datasets:
        (spec,) = ds.fkspecs
        paths = spec.fkpath
        (path,) = (paths,) if isinstance(paths,(str,Path)) else paths
        path = Path(path)
        grid = Grid.read(str(path))
        common = ds.commondata.metadata
        kine = common.load_kinematics(fill_to_three=False).xs("mid",axis=1,level=1)
        expected = kine[["Q2","x","y"]].to_numpy()
        limits = np.array(grid.bin_limits())
        np.testing.assert_array_equal(limits,np.repeat(expected[:,:,None],2,axis=2))
        np.testing.assert_array_equal(grid.bin_normalizations(),np.ones(len(kine)))
        if ds.op != "NULL" or spec.cfactors or not grid.metadata.get("description"):
            raise ValueError("Unexpected HERA NC DIS FK definition")
        loaded = spec.load_with_cuts(ds.cuts)
        np.testing.assert_array_equal(loaded.sigma.index.unique(level=0),ds.cuts.load())
        result.append({"dataset":ds.name,"file":str(path),"sha256":sha256(path.read_bytes()).hexdigest(),
                       "original_count":len(kine),"point_ids":ds.cuts.load().tolist(),
                       "variant":common.applied_variant,"units":"dimensionless reduced cross section",
                       "corrections":[],"fk_source_metadata":{k:v for k,v in grid.metadata.items()
                                   if k not in {"pinecard","runcard","results"}},
                       "photon_input_column_at_Q0":int(np.count_nonzero(loaded.sigma[0])) if 0 in loaded.sigma else 0})
    (output/"native-fk-binding.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("fit","study","output"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    run(a.fit,json.loads(a.study.read_text()),a.output)
