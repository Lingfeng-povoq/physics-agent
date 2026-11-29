"""Recover 4.1.6 weights with the TSR targets of the original training replica."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np
from validphys.api import API

from check_inputs import read_npz, read_yaml, seed_from


def network(card, replica, weights, q0, boundary, *, legacy_export=False):
    from n3fit.model_gen import ReplicaSettings, _pdfNN_layer_generator
    from n3fit.vpinterface import N3PDF

    fitting, params = card["fitting"], card["parameters"]
    if fitting["sum_rules"] != "TSR" or not fitting["fitbasis"].startswith("POLARIZED_"):
        raise ValueError("this recovery requires polarized TSR training")
    seed = 0 if legacy_export else seed_from(card["nnseed"], replica)
    settings = ReplicaSettings(
        seed=seed, nodes=params["nodes_per_layer"], activations=params["activation_per_layer"],
        initializer=params["initializer"], architecture=params["layer_type"],
        dropout_rate=params["dropout"],
    )
    # This is the native single-replica architecture that wrote the weights.
    # The stock 4.1.6 split passes seed 0 to this constructor after training.
    model = _pdfNN_layer_generator(
        [settings], flav_info=fitting["basis"], fitbasis=fitting["fitbasis"],
        impose_sumrule="TSR", replica_axis=False,
    )
    model.load_weights(weights)
    pdf = N3PDF(model, fit_basis=fitting["basis"],
                name=f"recovered-{replica}-{seed}", Q=q0)
    pdf.register_boundary(boundary)
    assert pdf.is_polarized
    targets = np.asarray(model.get_layer("impose_msr").get_layer("msr_weights").tsr_factors).ravel()
    return pdf, targets


def reexport(original, destination, card, theory, boundary, replica, name, capture, tol):
    from n3fit.io.writer import storefit
    from n3fit.vpinterface import compute_arclength, integrability_numbers

    shutil.copytree(original, destination)
    q0 = theory.get_description()["Q0"]
    weights = original / card["save"]
    export = f"{name}.exportgrid"
    original_grid = read_yaml(original / export)
    legacy, stock_targets = network(card, replica, weights, q0, boundary, legacy_export=True)
    stock_check = destination / "checked-stock.exportgrid"
    storefit(legacy, replica, stock_check, theory)
    np.testing.assert_allclose(read_yaml(stock_check)["pdfgrid"], original_grid["pdfgrid"],
                               atol=tol["network_grid_atol"], rtol=0)
    np.testing.assert_array_equal(stock_targets, read_npz(capture / "tsr-01.npz")["targets"].ravel())
    stock_check.unlink()

    pdf, targets = network(card, replica, weights, q0, boundary)
    np.testing.assert_array_equal(targets, read_npz(capture / "tsr-00.npz")["targets"].ravel())
    storefit(pdf, replica, destination / export, theory)
    native_meta = json.loads((original / f"{name}.json").read_text())
    revised = dict(native_meta, arc_lengths=compute_arclength(pdf).tolist(),
                   integrability=integrability_numbers(pdf).tolist())
    (destination / f"{name}.json").write_text(json.dumps(revised, indent=2) + "\n")
    assert (destination / card["save"]).read_bytes() == weights.read_bytes()
    return {
        "replica": replica, "training_seed": seed_from(card["nnseed"], replica),
        "training_targets": targets.tolist(), "stock_export_seed": 0, "stock_targets": stock_targets.tolist(),
        "weights_sha256": sha256(weights.read_bytes()).hexdigest(),
        "stock_export_sha256": sha256((original / export).read_bytes()).hexdigest(),
        "corrected_export_sha256": sha256((destination / export).read_bytes()).hexdigest(),
        "stock_integrability": native_meta["integrability"], "corrected_integrability": revised["integrability"],
    }


def main():
    import keras
    from n3fit.backends import set_initial_state

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("training_roots", nargs="+", type=Path)
    args = parser.parse_args()
    study = json.loads(args.study.read_text())
    name = study["fit_name"]
    card = read_yaml(args.training_roots[0] / "runcard.yml")
    boundary = API.pdf(pdf=card["datacuts"]["unpolarized_bc"])
    theory = API.theoryid(theoryid=card["theory"]["theoryid"])
    set_initial_state(debug=False, max_cores=1, double_precision=False)
    replicas = study["replicas"]
    for replica, root in zip(replicas, args.training_roots, strict=True):
        stage = json.loads((root / f"train-{replica}.json").read_text())
        assert stage["status"] == "completed" and (root / "runcard.yml").read_bytes() == (
            args.training_roots[0] / "runcard.yml").read_bytes()
    shutil.copytree(args.training_roots[0], args.output, ignore=shutil.ignore_patterns("nnfit", ".stage.lock"))
    summary = []
    for replica, root in zip(replicas, args.training_roots, strict=True):
        source = root / name / "nnfit" / f"replica_{replica}"
        target = args.output / name / "nnfit" / source.name
        capture = root / f"capture-{replica}"
        if root.resolve() != args.training_roots[0].resolve():
            for record in root.glob(f"train-{replica}.*"):
                shutil.copy2(record, args.output)
            shutil.copytree(capture, args.output / capture.name)
        summary.append(reexport(source, target, card, theory, boundary, replica, name,
                                capture, study["tolerances"]))
        keras.backend.clear_session()
    (args.output / "tsr-reexport.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
