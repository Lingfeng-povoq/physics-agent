"""Export one-channel native Future Test arrays using validphys 4.1.6."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import inspect
import json
from pathlib import Path

import lhapdf
import numpy as np
import yaml
from validphys import core, covmats, results
from validphys.convolution import predictions
from validphys.fkparser import load_fktable

from physics_agent.tools.commondata_ingestion import require_point_axis, require_source
from physics_agent.tools.lhapdf_members import native_value
from physics_agent.tools.nnpdf import local_api


def fingerprint(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path.read_bytes()).hexdigest()}


def card_args(card, contract):
    inputs = {key: card[key] for key in ("dataset_input", "theoryid", "use_cuts", "fit", "use_t0")}
    required = {
        "dataset_input": contract["dataset_input"], "theoryid": contract["theoryid"],
        "use_cuts": contract["selection"]["use_cuts"], "fit": contract["selection"]["source_fit"],
        "use_t0": contract["statistics"]["use_t0"],
    }
    expected_fits = {role: {"id": spec["fit"], "label": spec["label"]} for role, spec in contract["fits"].items()}
    if inputs != required or card["fits"] != expected_fits or card["use_pdferr"] is not True:
        raise ValueError("Runcard deviates from the fixed comparison contract")
    return inputs


def native_scores(dataset, prediction, covariance):
    data_result = results.DataResult(dataset, covariance, covmats.sqrt_covmat(covariance))
    scored = results.abs_chi2_data((data_result, prediction))
    return float(scored.central_result), int(scored.ndata)


def run(contract, card, published_assets, output):
    lhapdf.setVerbosity(0)
    inputs = card_args(card, contract)
    api = local_api()
    dataset = api.dataset(**inputs)
    cd = dataset.commondata.load()
    meta = dataset.commondata.metadata
    cut_ids = dataset.cuts.load()
    expected_ids = contract["selection"]["point_ids"]
    require_point_axis(cut_ids, expected_ids, "Native cut IDs")
    require_source(dataset.cuts.path, contract["selection"]["fit_mask_sha256"])
    require_point_axis(cd.central_values.index, range(1, cd.ndata + 1), "Full CommonData entries")
    (fk_spec,) = dataset.fkspecs
    require_source(fk_spec.fkpath, contract["theory_fk_sha256"])
    loaded_fk = load_fktable(fk_spec)
    fk_rows = list(map(int, loaded_fk.sigma.index.unique(level=0)))
    if loaded_fk.ndata != cd.ndata or not set(expected_ids) <= set(fk_rows) <= set(range(cd.ndata)):
        raise ValueError("Sparse native FK rows do not support the full published cut axis")
    require_point_axis(fk_rows, sorted(fk_rows), "Original sparse FK rows")
    require_point_axis(fk_spec.load_with_cuts(dataset.cuts).sigma.index.unique(level=0), expected_ids, "Cut FK rows")
    if dataset.op != "NULL" or fk_spec.cfactors or contract["legacy_name"] not in dataset.commondata.legacy_names:
        raise ValueError("Unexpected native FK operation, correction factors or release alias")
    theory = dataset.thspec.get_description()
    for key, expected in (("ID", contract["theoryid"]), ("PTO", contract["order_qcd"]),
                          ("FNS", contract["scheme"]), ("alphas", contract["theory_alpha_s_mz"])):
        if theory[key] != expected:
            raise ValueError(f"Theory field {key} differs from the frozen contract")

    original_kinematics = meta.load_kinematics(fill_to_three=False).xs("mid", axis=1, level=1)
    require_point_axis(original_kinematics.index, range(1, cd.ndata + 1), "Full native kinematics")
    full_kin = original_kinematics[["x", "Q2", "y"]].to_numpy()
    cut_cd = dataset.load_commondata()
    require_point_axis(cut_cd.central_values.index, cut_ids + 1, "Retained CommonData entries")
    data = cut_cd.central_values.to_numpy()
    require_point_axis(cut_cd.stat_errors.index, cut_ids + 1, "Retained experimental errors")
    covariance = api.covariance_matrix(**inputs, use_pdferr=False)
    evidence = {
        "dataset": dataset.name, "observable_units": meta.observable["units"], "cut_source": fingerprint(dataset.cuts.path),
        "commondata": [fingerprint(path) for path in (
            meta._parent.metadata_file, meta.path_data_central, meta.path_kinematics,
            *(meta._parent.folder / p for p in meta.data_uncertainties),
        )],
        "fk": fingerprint(fk_spec.fkpath), "theory_card": fingerprint(dataset.thspec.dbpath / f"{inputs['theoryid']}.yaml"),
        "theory": theory, "operation": dataset.op, "cfactors": [], "version": version("nnpdf"),
        "original_sparse_fk_ids": fk_rows,
        "omitted_original_fk_ids": sorted(set(range(cd.ndata)) - set(fk_rows)),
        "provider_source": {name: fingerprint(inspect.getsourcefile(module)) for name, module in (
            ("covariance", covmats), ("statistics", core), ("scores", results),
        )},
        "pdf": {},
    }
    arrays = dict(point_ids=np.asarray(cut_ids), original_ids=np.arange(len(full_kin)),
                  kinematics=full_kin, data=data, covariance_exp=covariance)
    for role, fit in card["fits"].items():
        name = fit["id"]
        pdf = core.PDF(name)
        asset = published_assets["fits"][role]
        if (not pdf.infopath.samefile(asset["pdf_info"]["path"])
                or pdf.error_type != "replicas" or pdf.get_members() != len(asset["member_ids"])):
            raise ValueError(f"Native lookup resolved an unexpected grid for {name}")
        require_source(pdf.infopath, asset["pdf_info"]["sha256"])
        for grid in asset["pdf_grids"]:
            require_source(grid["path"], grid["sha256"])
        require_point_axis([native_value(member, "memberID") for member in pdf.load().members],
                           asset["member_ids"], f"{name} LHAPDF members")
        frame = predictions(dataset, pdf)
        require_point_axis(frame.index, expected_ids, f"{name} native prediction points")
        require_point_axis(frame.columns, asset["member_ids"], f"{name} native prediction members")
        theory_result = results.ThPredictionsResult(frame, pdf.stats_class, [dataset.name],
                                                    fit["label"], pdf=pdf, theoryid=dataset.thspec.id)
        prediction = frame.to_numpy()
        np.testing.assert_array_equal(theory_result.central_value, prediction[:, 0])
        np.testing.assert_array_equal(theory_result.error_members, prediction[:, 1:])
        native_data = results.DataResult(dataset, covariance, covmats.sqrt_covmat(covariance))
        total = covmats.pdferr_plus_covmat((native_data, theory_result), pdf, covariance)
        chi_exp, n_exp = native_scores(dataset, theory_result, covariance)
        chi_tot, n_tot = native_scores(dataset, theory_result, total)
        if n_exp != len(cut_ids) or n_tot != n_exp:
            raise ValueError("Native score point count differs from the prediction axis")
        arrays.update({f"{role}_{key}": array for key, array in {
            "member_ids": frame.columns.to_numpy(), "predictions": prediction,
            "central": theory_result.central_value, "covariance_pdf": total - covariance,
            "covariance_tot": total, "chi2_native": np.array([chi_exp, chi_tot]),
        }.items()})
        evidence["pdf"][role] = {"id": name, "selected_point_ids": list(map(int, frame.index)),
                                  "member_ids": asset["member_ids"], "pdf_info": asset["pdf_info"]}
        print(f"Stored {name}, {len(cut_ids)} retained rows and {prediction.shape[1]} complete members", flush=True)
    output.mkdir(parents=True)
    with (output / "native.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    with (output / "native-identity.json").open("x") as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False, default=str)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("contract", "runcard", "assets", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run(json.loads(args.contract.read_text()), yaml.safe_load(args.runcard.read_text()),
        json.loads(args.assets.read_text()), args.output)


if __name__ == "__main__":
    main()
