"""Check PineAPPL FK identity and physical point coordinates against the publication."""

import argparse
import ast
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from pineappl.grid import Grid


def check_fk(config, points, comparison, fk, output):
    observable, native = config["observable"], config["native"]
    with points.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = np.array([int(row["point_id"]) for row in rows])
    np.testing.assert_array_equal(ids, np.arange(config["source"]["rows"]))
    xyz = np.array([[float(row[name]) for name in ("Q2_GeV2", "x", "y")] for row in rows])
    provenance = json.loads(comparison.read_text())["dataset"]
    (fk_provenance,) = provenance["fk_tables"]
    (fk_file,) = fk_provenance["fk_files"]
    digest = sha256(fk.read_bytes()).hexdigest()
    if digest != fk_file["sha256"] or digest != native["fk_sha256"]:
        raise ValueError("FK fingerprint differs from the native comparison")
    grid = Grid.read(str(fk))
    metadata = grid.metadata
    card = json.loads(metadata["runcard"])
    hard_theory = ast.literal_eval(metadata["theory"])
    if (metadata["arxiv"] != config["source"]["arxiv"].split("v")[0]
            or metadata["fktable_id"] != native["fk_embedded_id"]
            or metadata["initial_state_1"] != "2212" or metadata["initial_state_2"] != "-11"
            or metadata["y_label"] != "sigr" or metadata["y_unit"] != ""
            or [metadata[f"x{i}_label"] for i in (1, 2, 3)] != ["Q2", "x", "y"]
            or [metadata[f"x{i}_unit"] for i in (1, 2, 3)] != ["GeV^2", "", ""]
            or card["prDIS"] != "NC" or card["ProjectileDIS"] != "positron"
            or card["PolarizationDIS"] != observable["beam_polarisation"] or card["TargetDIS"] != "proton"
            or list(card["observables"]) != [native["fk_observable"]]):
        raise ValueError("PineAPPL identity, DIS process, beam or units differ from the measurement")
    embedded = np.array([[point[name] for name in ("Q2", "x", "y")]
                         for point in card["observables"][native["fk_observable"]]])
    limits = np.array(grid.bin_limits())
    # The grid describes DIS evaluation points, so both sides of each cell are
    # the same point coordinate, and the native normalisations are one.
    np.testing.assert_array_equal(embedded, xyz)
    np.testing.assert_array_equal(limits, np.repeat(xyz[:, :, None], 2, axis=2))
    np.testing.assert_array_equal(grid.bin_normalizations(), np.ones(len(ids)))
    np.testing.assert_array_equal(fk_provenance["original_point_ids"], ids)
    retained = np.array(fk_provenance["retained_point_ids"])
    np.testing.assert_array_equal(retained, provenance["cuts"]["selected_ids"])
    for key, value in native["fk_expected_theory"].items():
        if hard_theory[key] != value:
            raise ValueError(f"Unexpected embedded FK theory setting {key}")
    with output.open("x") as stream:
        json.dump({
            "fk_sha256": digest, "native_theoryid": provenance["theoryid"],
            "native_theory_card": provenance["theory"], "embedded_hard_theory": hard_theory,
            "embedded_provenance": {key: val for key, val in metadata.items()
                                    if key not in {"pinecard", "runcard", "results", "theory"}},
            "kinematic_axis": ["Q2", "x", "y"], "full_point_ids": ids.tolist(),
            "retained_point_ids": retained.tolist(), "point_coordinates": xyz.tolist(),
            "normalizations_are_one": True, "exact_bin_limits_and_observable_coordinates": True,
        }, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "points", "comparison", "fk", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    check_fk(json.loads(args.config.read_text()), args.points, args.comparison, args.fk, args.output)


if __name__ == "__main__":
    main()
