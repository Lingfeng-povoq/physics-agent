"""Re-export one archived 4.7b TSR member and verify its predictions in a fresh process."""

import argparse
from importlib.metadata import version
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from analyse import data_prediction
from check_inputs import read_npz, read_yaml, seed_from
from restore import network, reexport

from physics_agent.state.records import sha256
from physics_agent.tools.nnpdf import local_api


# The routine reuses private constructors. Gate the exact implementation it was tested against.
FINGERPRINTS = {
    "model_gen.py": "10aab8095355a728fa445a46651c7c7af74a09f1e630cae2d35db79c49686288",
    "layers/msr_normalization.py": "74b2db620beecea8fd9a50451bf065aa8ac1a82371404223a7b1c77f852ca8c4",
}


def verify_runtime(card_path):
    original = Path(__file__).with_name("dis-nlo.yml")
    if sha256(card_path) != sha256(original):
        raise ValueError("The replay route requires the original 4.7b single-member dense polarized TSR runcard")
    if version("nnpdf") != "4.1.6":
        raise ValueError("The archived TSR reconstruction requires NNPDF 4.1.6")
    root = Path(find_spec("n3fit").origin).parent
    for relative, expected in FINGERPRINTS.items():
        if sha256(root / relative) != expected:
            raise ValueError(f"Unverified n3fit implementation for TSR replay: {relative}")


def replay(evidence, output, replica):
    fit_source = evidence / "native-fit"
    card_path = fit_source / "runcard.yml"
    verify_runtime(card_path)

    study = json.loads(Path(__file__).with_name("study.json").read_text())
    name = study["fit_name"]
    tolerances = study["tolerances"]
    card = read_yaml(card_path)
    member_dir = f"replica_{replica}"
    record = next(r for r in json.loads((fit_source / "tsr-reexport.json").read_text()) if r["replica"] == replica)
    archive = fit_source / name / "nnfit" / member_dir
    stock = evidence / "stock-native" / member_dir
    grid, metadata = f"{name}.exportgrid", f"{name}.json"
    weights = archive / card["save"]
    hashes = {
        weights: record["weights_sha256"],
        stock / grid: record["stock_export_sha256"],
        archive / grid: record["corrected_export_sha256"],
    }
    for path, expected in hashes.items():
        if sha256(path) != expected:
            raise ValueError(f"Archived input does not match its identity: {path}")
    if seed_from(card["nnseed"], replica) != record["training_seed"]:
        raise ValueError("Archived seed does not match the runcard and original member ID")

    api = local_api()
    boundary = api.pdf(pdf=card["datacuts"]["unpolarized_bc"])
    if boundary.is_polarized:
        raise ValueError("The DIS ratio denominator requires the unpolarized boundary")
    theory = api.theoryid(theoryid=card["theory"]["theoryid"])
    desc = theory.get_description()
    if desc["QED"] != 0:
        raise ValueError("This TSR route is restricted to QCD and has no photon input")

    from n3fit.backends import set_initial_state

    set_initial_state(debug=False, max_cores=1, double_precision=False)
    output.mkdir()
    destination = output / member_dir
    with TemporaryDirectory(dir=output) as temporary:
        original = Path(temporary)
        for path in (stock / grid, stock / metadata, weights):
            shutil.copy2(path, original / path.name)
        derived = reexport(original, destination, card, theory, boundary, replica, name,
                           fit_source / f"capture-{replica}", tolerances)

    np.testing.assert_array_equal(derived["training_targets"], record["training_targets"])
    np.testing.assert_array_equal(derived["stock_targets"], record["stock_targets"])
    expected_export = read_yaml(archive / grid)
    replayed_export = read_yaml(destination / grid)
    expected_grid = np.asarray(expected_export.pop("pdfgrid"))
    replayed_grid = np.asarray(replayed_export.pop("pdfgrid"))
    if replayed_export != expected_export:
        raise ValueError("The restored export axes or header differ from the archive")
    grid_atol = tolerances["network_grid_atol"]
    np.testing.assert_allclose(replayed_grid, expected_grid, atol=grid_atol, rtol=0)
    expected_meta = json.loads((archive / metadata).read_text())
    replayed_meta = json.loads((destination / metadata).read_text())
    for key in ("arc_lengths", "integrability"):
        np.testing.assert_allclose(replayed_meta[key], expected_meta[key], atol=grid_atol, rtol=0)
    for key in replayed_meta.keys() - {"arc_lengths", "integrability"}:
        if replayed_meta[key] != expected_meta[key]:
            raise ValueError(f"Original training metadata changed: {key}")

    axes = read_npz(evidence / "results/networks/inputs.npz")
    axis = list(zip(axes["group"], axes["dataset"], axes["point_id"], strict=True))
    cut_options = {key: card["datacuts"][key] for key in ("q2min", "w2min")}
    datasets = {
        item["dataset"]: api.dataset(dataset_input=item, theoryid=theory.id, use_cuts="internal",
                                     filter_defaults=cut_options)
        for item in card["dataset_inputs"]
    }
    pdf, targets = network(card, replica, weights, desc["Q0"], boundary)
    np.testing.assert_array_equal(targets, record["training_targets"])
    predictions, _ = data_prediction(datasets, axis, pdf, boundary, tolerances)
    expected = read_npz(evidence / "results/networks" / f"replica-{replica}.npz")["data_prediction"]
    np.testing.assert_allclose(predictions[0], expected, atol=tolerances["fk_arithmetic_atol"], rtol=0)
    np.savez_compressed(output / "predictions.npz", dataset=axes["dataset"], point_id=axes["point_id"],
                        restored=predictions[0], archived=expected)
    result = {
        **derived,
        "status": "passed",
        "derived_from": {"evidence": str(evidence.resolve()), "member": member_dir,
                         "runcard_sha256": sha256(card_path), "archived_corrected_export_sha256": hashes[archive / grid],
                         "archived_stock_metadata_sha256": sha256(stock / metadata),
                         "archived_corrected_metadata_sha256": sha256(archive / metadata)},
        "derived_metadata_sha256": sha256(destination / metadata),
        "n3fit_fingerprints": FINGERPRINTS,
        "points": len(expected),
        "prediction_max_abs": float(np.max(np.abs(predictions[0] - expected))),
        "export_grid_max_abs": float(np.max(np.abs(replayed_grid - expected_grid))),
        "metadata_max_abs": {
            key: float(np.max(np.abs(np.asarray(replayed_meta[key]) - expected_meta[key])))
            for key in ("arc_lengths", "integrability")
        },
        "tolerances": {"export_and_metadata_atol": grid_atol, "prediction_atol": tolerances["fk_arithmetic_atol"]},
    }
    (output / "replay.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replica", type=int, default=1, choices=(1, 2, 3, 4))
    args = parser.parse_args()
    replay(args.evidence, args.output, args.replica)


if __name__ == "__main__":
    main()
