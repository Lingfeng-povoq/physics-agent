"""Run the native validphys comparison against a local overlay or the installed release."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import yaml

from physics_agent.tools.commondata_ingestion import require_native_files, require_point_axis, require_source
from physics_agent.tools.nnpdf import local_loader
from physics_agent.tools.nnpdf_comparison import compare_nnpdf_dataset, prepare_nnpdf_dataset


def save_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, allow_nan=False)
        stream.write("\n")


def data_files(folder, observable):
    return [folder / "metadata.yaml", *(folder / f"{key}_{observable}.yaml"
                                        for key in ("data", "kinematics", "uncertainties"))]


def native_comparison(config, overlay, theories, output):
    from lhapdf import setVerbosity
    from nnpdf_data.utils import DEFAULT_PATH_VPDATA, get_nnpdf_profile

    setVerbosity(0)
    dataset = config["observable"]["dataset"]
    native = config["native"]
    setname, observable = dataset.rsplit("_", 1)
    root = (DEFAULT_PATH_VPDATA if overlay is None else overlay / "commondata").resolve(strict=True)
    expected = data_files(root / setname, observable)
    for path in expected:
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing or indirect CommonData input {path}")

    fk_path = require_source(
        theories / f"theory_{native['theoryid']}" / "fastkernel" / (native["fk"] + ".pineappl.lz4"),
        native["fk_sha256"],
    )
    output.mkdir(parents=True)
    profile_path = output / "profile.json"
    save_json(profile_path, {
        "nnpdf_share": str(output.resolve() / "share"),
        "theories_path": str(theories.resolve(strict=True)),
        "data_path": [str(root)],
    })
    # Native global cut-rule compilation resolves unrelated registered dataset names.
    profile = get_nnpdf_profile(profile_path)
    if profile["data_path"][0].resolve() != root:
        raise ValueError("Native profile did not prioritize the selected data directory")
    print(datetime.now().astimezone().isoformat(), f"starting {dataset} from {root}", flush=True)

    declared = yaml.safe_load(expected[0].read_text())
    candidates = [entry for entry in declared["implemented_observables"]
                  if entry["observable_name"] == observable]
    (entry,) = candidates
    if (declared["setname"] != setname or entry["process_type"] != config["observable"]["process_type"]
            or entry["observable"]["units"] != "" or entry["ndata"] != config["source"]["rows"]
            or entry["kinematic_coverage"] != list(config["observable"]["kinematic_variables"])
            or entry["theory"]["operation"].upper() != native["operation"].upper()
            or entry["theory"]["conversion_factor"] != native["conversion_factor"]
            or entry["theory"]["FK_tables"] != [[native["fk"]]]):
        raise ValueError("Released observable, units, kinematics or FK binding differs from the contract")

    commondata = local_loader(profile).check_commondata(dataset, variant=native["variant"]).load()
    require_point_axis(commondata.central_values.index, range(1, config["source"]["rows"] + 1),
                       "Full one-based CommonData entries")
    prepared = prepare_nnpdf_dataset(
        dataset, theoryid=native["theoryid"], unit=config["observable"]["unit"], variant=native["variant"],
        cfactors=native["cfactors"], cuts=native["cuts"], covariance=native["covariance"],
        t0_pdf=native["t0_pdf"], profile=profile,
    )
    provenance = prepared.provenance
    require_native_files(provenance["dataset_files"], expected)
    full_kine = commondata.kinematics
    x, q2 = full_kine["kin1"].to_numpy(), full_kine["kin2"].to_numpy()
    cut_mask = (q2 > native["q2_min_GeV2"]) & ((1 - x) * q2 / x > native["w2_massless_min_GeV2"])
    cut_ids = np.flatnonzero(cut_mask)
    if len(cut_ids) != native["expected_cut_count"]:
        raise ValueError("Unexpected cut point count")
    for key in ("native_ids", "selected_ids"):
        require_point_axis(provenance["cuts"][key], cut_ids, f"Native {key}")
    (fk,) = provenance["fk_tables"]
    if (provenance["fk_operation"] != native["operation"].upper()
            or len(fk["fk_files"]) != 1 or fk["correction_files"]
            or Path(fk["fk_files"][0]["path"]) != fk_path
            or fk["fk_files"][0]["sha256"] != native["fk_sha256"]
            or fk["hadronic"] or fk["protected_ratio_denominator"]):
        raise ValueError("Unexpected FK file, operation or correction binding")
    require_point_axis(fk["original_point_ids"], range(len(x)), "Original FK rows")
    require_point_axis(fk["retained_point_ids"], cut_ids, "Retained FK rows")

    result = compare_nnpdf_dataset(prepared, native["pdf"], replica_ddof=native["replica_ddof"])
    comp = result["comparisons"][native["pdf"]]
    require_point_axis(comp["member_ids"], range(native["member_count"]), "LHAPDF members")
    ref = provenance["covariance"]["t0_reference"]
    require_point_axis(ref["point_ids"], cut_ids, "t0 point axis")
    if ref["member"] != native["t0_member"]:
        raise ValueError("The covariance uses an unexpected reference member")
    save_json(output / "comparison.json", result)
    if overlay is not None:
        with (overlay / "points.csv").open(newline="") as stream:
            points = list(csv.DictReader(stream))
        require_point_axis((int(row["point_id"]) for row in points), range(len(x)), "Source points")
        with (output / "cuts.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[*points[0], "retained", "cut_position"])
            writer.writeheader()
            positions = {point: pos for pos, point in enumerate(cut_ids)}
            for row in points:
                point = int(row["point_id"])
                writer.writerow({**row, "retained": point in positions, "cut_position": positions.get(point)})
    print(datetime.now().astimezone().isoformat(), f"saved {len(cut_ids)} points x {len(comp['member_ids'])} members")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--overlay", type=Path)
    selection.add_argument("--installed", action="store_true")
    parser.add_argument("--theories", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    native_comparison(json.loads(args.config.read_text()), args.overlay, args.theories, args.output)


if __name__ == "__main__":
    main()
