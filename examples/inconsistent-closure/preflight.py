"""Verify native export, read-back and fitting/sampling matrices before training."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np
from validphys.convolution import central_predictions

from error_model import check_export, components, joint, read
from physics_agent.tools.commondata_ingestion import require_point_axis
from physics_agent.tools.nnpdf import local_api


def preflight(work, study, output):
    card = read(work / study["names"]["control"] / "filter.yml")
    api = local_api()
    base = dict(dataset_inputs=card["dataset_inputs"], theoryid=study["theoryid"], use_cuts="internal",
                filter_defaults={key: card["datacuts"][key] for key in ("q2min", "w2min")},
                added_filter_rules=card["added_filter_rules"], diagonal_basis=False)
    datasets = [api.dataset(dataset_input=item, **{k: v for k, v in base.items() if k != "dataset_inputs"})
                for item in card["dataset_inputs"]]
    reference = api.pdf(pdf=study["fakepdf"])
    if reference.load_t0().central_member.memberID != 0:
        raise ValueError("Expected central member 0 as the common generation law")
    output.mkdir(parents=True)
    parts, rows, clouds, source_records = [], [], [], []
    for ds, count in zip(datasets, study["expected_counts"], strict=True):
        name = ds.name
        meta = ds.commondata.metadata
        ids = ds.cuts.load()
        if len(ids) != count or ds.weight != 1:
            raise ValueError("Unexpected cut point count or dataset weight")
        pred = central_predictions(ds, reference)
        require_point_axis(pred.index, ids, "Native T0 axis")
        t0 = pred[0].to_numpy()
        kine = meta.load_kinematics(fill_to_three=False).xs("mid", axis=1, level=1).loc[ids + 1]
        (error_file,) = [meta._parent.folder / filename for filename in meta.data_uncertainties]
        raw = output / "raw" / name
        raw.mkdir(parents=True)
        shutil.copyfile(meta.path_data_central, raw / "data.yml")
        shutil.copyfile(error_file, raw / "errors.yml")
        parts.append(components(raw / "data.yml", raw / "errors.yml", ids, t0, name, study["selector"]))
        rows.extend((name,int(i),*map(float,kine.loc[i + 1, ["x","Q2","y"]])) for i in ids)
        clouds.append(t0)
        files = [meta._parent.metadata_file, meta.path_kinematics, meta.path_data_central, error_file,
                 *((ds.fkspecs[0].fkpath,) if isinstance(ds.fkspecs[0].fkpath,Path) else ds.fkspecs[0].fkpath)]
        source_records.append({"dataset":name,"variant":meta.applied_variant,
                               "files":[{"path":str(p),"sha256":sha256(p.read_bytes()).hexdigest()} for p in files],
                               "selected":[{"key":key,"source":source,**parts[-1][1][key]} for key,source in parts[-1][5]]})
    t0 = np.concatenate(clouds)
    c_gen, b_true, source_names = joint(parts, 1.0)
    opts = study["tolerances"]
    close = dict(rtol=opts["matrix_rtol"], atol=opts["matrix_atol"])
    target_sizes = np.cumsum([0,*study["expected_counts"]])
    result = {"t0":t0,"covariance_gen":c_gen,"source_modes":b_true,"source_names":source_names,
              "dataset":np.array([row[0] for row in rows]),"point_ids":np.array([row[1] for row in rows]),
              "kinematics":np.array([row[2:] for row in rows])}
    expected_l1 = None
    for arm in ("control","underestimated","identity"):
        name = study["names"].get(arm, "pa46b_hera_identity")
        fit = work / name
        scale = study["lambda"].get(arm,1.0)
        c_expected, modes, _ = joint(parts, scale)
        with np.load(work / f"{arm}-outer.npz") as outer:
            np.testing.assert_array_equal(outer["t0"], t0)
            np.testing.assert_allclose(outer["covariance"], c_gen, **close)
            if int(outer["seed"]) != study["filterseed"]:
                raise ValueError("Unexpected outer seed")
            l1 = outer["l1"]
            if expected_l1 is None:
                expected_l1 = l1
            np.testing.assert_array_equal(l1, expected_l1)
        for pos, ds in enumerate(datasets):
            folder = fit / "filter" / ds.name
            ids = ds.cuts.load()
            ix = slice(target_sizes[pos], target_sizes[pos + 1])
            require_point_axis(np.loadtxt(folder / f"FKMASK_{ds.name}.dat", dtype=int), ids, "Saved cut axis")
            new_data = read(folder / f"filtered_data_{ds.name}.yaml")
            np.testing.assert_array_equal(np.array(new_data["data_central"])[ids], l1[ix])
            check_export(parts[pos], folder / f"filtered_uncertainties_{ds.name}.yaml", ids, l1[ix], scale)
        args = dict(base, fit=name, use_fitcommondata=True, t0theoryid=study["theoryid"], use_t0=True,
                    t0pdfset=study["fakepdf"], separate_multiplicative=False, use_t0_sampling=True)
        sample = api.dataset_inputs_sampling_covmat(**args)
        fitted = api.dataset_inputs_fitting_covmat(**args)
        for matrix in (sample,fitted):
            np.linalg.cholesky(matrix)
            np.testing.assert_allclose(matrix, c_expected, **close)
        result.update({f"{arm}_sampling":sample,f"{arm}_fitting":fitted,f"{arm}_modes":modes})
    result["l1"] = expected_l1
    np.savez_compressed(output / "pretrain.npz", **result)
    (output / "sources.json").write_text(json.dumps(source_records,indent=2)+"\n")
    print(f"Native input and matrix checks passed for {len(t0)} points, with {sum(len(p[5]) for p in parts)} selected sources")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work","study","output"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    preflight(args.work,json.loads(args.study.read_text()),args.output)
