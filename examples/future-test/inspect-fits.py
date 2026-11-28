"""Stage official fit archives and prove the training set inclusion relationship."""

import argparse
import json
from pathlib import Path
import tarfile

import numpy as np
from nnpdf_data import validphys_compatibility
import yaml

from physics_agent.state.records import sha256
from physics_agent.tools.commondata_ingestion import require_point_axis, require_source


def fingerprint(path):
    path = path.absolute()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def save_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def inspect_fit(archive, spec, contract, output, references):
    name = spec["fit"]
    if archive.name != name + ".tar.gz":
        raise ValueError("Unexpected fit archive name")
    with tarfile.open(archive, "r:gz") as tf:
        members = tf.getmembers()
        if not members or any(Path(member.name).parts[0] != name for member in members):
            raise ValueError("Fit archive layout does not match its official identifier")
        tf.extractall(output / "results", members, filter="data")
    root = output / "results" / name
    card_path = root / "filter.yml"
    if card_path.read_bytes() != (references / f"{name}.yml").read_bytes():
        raise ValueError("Complete fit archive disagrees with the preregistered fit card")
    card = yaml.safe_load(card_path.read_text())
    lockfile_path = root / "filter" / "input" / "lockfile.yaml"
    lockfile = yaml.safe_load(lockfile_path.read_text())
    if lockfile["dataset_inputs"] != card["dataset_inputs"] or lockfile["theory"] != card["theory"]:
        raise ValueError("Archived input lockfile disagrees with the fit card")
    entries, by_alias = [], {}
    for entry in card["dataset_inputs"]:
        alias = entry["dataset"]
        canonical, variant = validphys_compatibility.legacy_to_new_map(alias, None)
        folder = root / "filter" / alias
        mask_file, data_file = folder / f"FKMASK_{alias}.dat", folder / f"DATA_{alias}.dat"
        point_ids = np.loadtxt(mask_file, dtype=int, ndmin=1)
        require_point_axis(point_ids, sorted(point_ids), f"{name}:{alias} archived points")
        record = {"alias": alias, "dataset": canonical, "native_variant": variant,
                  "fit_inputs": entry, "point_count": len(point_ids), "point_ids": point_ids.tolist(),
                  "mask": fingerprint(mask_file), "filtered_data": fingerprint(data_file)}
        entries.append(record)
        by_alias[alias] = record
    filtered_dirs = sorted(path.name for path in (root / "filter").iterdir() if path.is_dir())
    support_dirs = sorted(set(filtered_dirs) - set(by_alias))
    if not set(by_alias) <= set(filtered_dirs) or set(support_dirs) - {"input"}:
        raise ValueError(f"Archived filtered measurements and runcard differ for {name}")

    postfit = root / "postfit" / name
    info = postfit / f"{name}.info"
    metadata = yaml.safe_load(info.read_text())
    count = int(metadata["NumMembers"])
    if (metadata["ErrorType"] != "replicas" or count < 5
            or metadata["OrderQCD"] != contract["order_qcd"]
            or metadata["FlavorScheme"] != "variable"):
        raise ValueError("Published ensemble is incompatible with the declared MC/NNLO comparison")
    grids = [postfit / f"{name}_{idx:04d}.dat" for idx in range(count)]
    if set(postfit.glob(f"{name}_*.dat")) != set(grids):
        raise ValueError(f"Incomplete or extra LHAPDF members for {name}")
    headers = []
    for index, grid in enumerate(grids):
        with grid.open() as stream:
            header = {}
            for line in stream:
                if line.strip() == "---":
                    break
                key, value = line.strip().split(":", 1)
                header[key] = value.strip()
        if header.get("PdfType", "").lower() not in ({"central", "replica"} if index == 0 else {"replica"}):
            raise ValueError(f"Unexpected PDF header in {grid}")
        headers.append({"lhapdf_id": index, "statistical_role": "member 0" if index == 0 else "error replica",
                        "published_header": header})
    return {
        **spec, "archive": fingerprint(archive) | {"url": f"https://data.nnpdf.science/fits/{archive.name}"},
        "fit_card": fingerprint(card_path), "fit_input_lockfile": fingerprint(lockfile_path),
        "archived_filtered_directories": filtered_dirs,
        "archived_fit_support_directories": support_dirs,
        "training_entries": entries, "theory": card["theory"], "training_datacuts": card["datacuts"],
        "parameters": card["fitting"]["parameters"], "preprocessing_basis": card["fitting"]["basis"],
        "fitbasis": card["fitting"]["fitbasis"], "seeds": {k: card["fitting"][k] for k in ("trvlseed", "nnseed", "mcseed")},
        "positivity": card.get("positivity"), "integrability": card.get("integrability"),
        "pdf_info": fingerprint(info), "pdf_grids": [fingerprint(path) for path in grids],
        "member_ids": list(range(count)), "member_headers": headers, "grid_metadata": {key: metadata[key] for key in (
            "NumMembers", "ErrorType", "OrderQCD", "FlavorScheme", "AlphaS_MZ", "AlphaS_OrderQCD",
        )},
    }


def stage(archives, contract, references, output):
    output.mkdir(parents=True)
    fits = {role: inspect_fit(archives / (spec["fit"] + ".tar.gz"), spec, contract, output, references)
            for role, spec in contract["fits"].items()}
    past, future = fits["past"], fits["future"]
    keep = ["theory", "training_datacuts", "parameters", "preprocessing_basis", "fitbasis",
            "positivity", "integrability", "seeds"]
    matched = [key for key in keep if past[key] == future[key]]
    if past["theory"] != {"theoryid": contract["theoryid"]} or "theory" not in matched:
        raise ValueError("Fitted theory differs from the frozen common theory")
    if any(past["grid_metadata"][key] != future["grid_metadata"][key]
           for key in ("OrderQCD", "FlavorScheme", "AlphaS_MZ", "AlphaS_OrderQCD")):
        raise ValueError("Published perturbative settings are not comparable")
    target = contract["dataset_input"]["dataset"]
    in_past = {entry["dataset"]: entry for entry in past["training_entries"]}
    in_future = {entry["dataset"]: entry for entry in future["training_entries"]}
    if (len(in_past) != len(past["training_entries"]) or len(in_future) != len(future["training_entries"])
            or any(name.startswith("HERA") for name in in_past) or target in in_past or target not in in_future
            or not in_past.keys() < in_future.keys()):
        raise ValueError("The actual released training selections do not support this Future Test")
    target_entry = in_future[target]
    if (target_entry["alias"] != contract["legacy_name"] or
            target_entry["native_variant"] != contract["dataset_input"]["variant"] or
            target_entry["fit_inputs"].get("cfac", []) != contract["dataset_input"]["cfac"]):
        raise ValueError("The fit target has different variant or correction factors")
    require_source(target_entry["mask"]["path"], contract["selection"]["fit_mask_sha256"])
    require_point_axis(target_entry["point_ids"], contract["selection"]["point_ids"], "Archived evaluation points")
    shared_masks_differ, shared_data_differ = [], []
    for name, entry in in_past.items():
        other = in_future[name]
        if entry["fit_inputs"] != other["fit_inputs"] or entry["native_variant"] != other["native_variant"]:
            raise ValueError(f"Shared input {name} changed variant or corrections")
        if entry["point_ids"] != other["point_ids"]:
            shared_masks_differ.append(name)
        if entry["filtered_data"]["sha256"] != other["filtered_data"]["sha256"]:
            shared_data_differ.append(name)
    if shared_masks_differ:
        raise ValueError(f"Shared training point selections differ: {shared_masks_differ}")
    lha = output / "lhapdf"
    lha.mkdir()
    for fit in fits.values():
        info = Path(fit["pdf_info"]["path"])
        (lha / fit["fit"]).symlink_to(info.parent, target_is_directory=True)
    save_json(output / "training-membership.json", {
        "fits": fits, "shared_actual_point_masks_match": True, "shared_filtered_data_files_differ": shared_data_differ,
        "target": target_entry, "additional_future_datasets": sorted(in_future.keys() - in_past.keys()),
        "method_fields_that_match": matched, "method_fields_that_differ": sorted(set(keep) - set(matched)),
        "native_alias_mapping": fingerprint(Path(validphys_compatibility.__file__).parent / "commondata/dataset_names.yml"),
        "historical_method": "NNPDF4.0 fixed-method retrospective comparison; the fit-card t0 reference and shared preprocessing are declared above.",
        "method_source": "https://doi.org/10.1140/epjc/s10052-022-10328-7",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archives", "contract", "references", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    stage(args.archives.resolve(strict=True), json.loads(args.contract.read_text()),
          args.references, args.output.resolve())


if __name__ == "__main__":
    main()
