#!/usr/bin/env python
"""Independently recompute Level-0 recovery from the saved measurement-axis arrays."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    study = json.loads(args.study.read_text())
    limits = study["tolerances"]
    a = args.analysis
    report = json.loads((a / "metrics.json").read_text())
    with (a / "predictions.csv").open(newline="") as stream:
        table = list(csv.DictReader(stream))

    def column(name):
        return np.asarray([float(row[name]) for row in table])

    ids = np.asarray([int(row["id"]) for row in table])
    assert len(ids) == study["selected_points_expected"] == len(set(ids))
    np.testing.assert_array_equal(ids, np.load(a / "covariance-axis.npy", allow_pickle=False))
    cov = np.load(a / "covariance.npy", allow_pickle=False)
    assert cov.shape == (len(ids), len(ids))
    np.testing.assert_allclose(cov, cov.T, atol=1e-16, rtol=0)
    assert np.isfinite(cov).all() and np.linalg.eigvalsh(cov).min() > 0
    np.testing.assert_allclose(np.sqrt(cov.diagonal()), column("sigma_t0"), atol=2e-15)
    truth = column("pseudodata")
    np.testing.assert_allclose(truth, column("validphys_law"), atol=limits["pseudodata_atol"],
                               rtol=limits["pseudodata_rtol"])
    result = {}
    selected = set(report["postfit_mapping"].values())

    def score(prediction, selected_rows):
        delta = (prediction - truth)[selected_rows]
        if not np.isfinite(delta).all() or not len(delta):
            raise ValueError("nonfinite or empty verification residual")
        matrix = cov[np.ix_(selected_rows, selected_rows)]
        eig, vectors = np.linalg.eigh(matrix)
        value = float(np.sum((vectors.T @ delta)**2 / eig))
        return value, value / len(delta)

    first_labels = None
    n3fit_max_abs = 0.
    for member in study["replicas"]:
        network = column(f"network_{member}")
        evolved = column(f"evolved_{member}")
        np.testing.assert_allclose(network, evolved, atol=limits["grid_readback_abs"],
                                   rtol=limits["grid_readback_rel"])
        labels = np.asarray([row[f"split_{member}"] for row in table])
        assert set(labels) == {"train", "validation"}
        if first_labels is not None:
            np.testing.assert_array_equal(labels, first_labels)
        first_labels = labels
        result[member] = {}
        for name, mask in (("all", np.ones(len(ids), dtype=bool)), ("train", labels == "train"),
                           ("validation", labels == "validation")):
            native_entry = report["members"][str(member)]["scores"][name]
            for path, prediction in (("network", network), ("evolved", evolved)):
                chi2, norm = score(prediction, mask)
                native_readout = native_entry[path]
                assert native_readout["points"] == int(mask.sum())
                np.testing.assert_allclose(chi2, native_readout["validphys_chi2"], atol=1e-12, rtol=1e-11)
                np.testing.assert_allclose(norm, native_readout["chi2_per_point"], atol=1e-13, rtol=1e-11)
                if path == "network":
                    trainer = native_entry["native_n3fit_chi2_per_point"]
                    np.testing.assert_allclose(norm, trainer, atol=limits["native_chi2_abs"],
                                               rtol=limits["native_chi2_rel"])
                    n3fit_max_abs = max(n3fit_max_abs, abs(norm - trainer))
                else:
                    result[member][name] = norm
        passes = all(v <= limits["fit_chi2_per_point_max"] for v in result[member].values())
        assert passes == report["members"][str(member)]["recovery_passed"]

    assert selected
    central = column("evolved_central")
    replica_mean = np.mean([column(f"evolved_{member}") for member in selected], axis=0)
    np.testing.assert_allclose(central, replica_mean, atol=limits["grid_readback_abs"],
                               rtol=limits["grid_readback_rel"])
    central_scores = {}
    for name, mask in (("all", np.ones(len(ids), dtype=bool)), ("train", first_labels == "train"),
                       ("validation", first_labels == "validation")):
        chi2, normalized = score(central, mask)
        saved = report["postfit_central"][name]
        assert saved["points"] == int(mask.sum())
        np.testing.assert_allclose([chi2, normalized], [saved["chi2"], saved["chi2_per_point"]],
                                   atol=1e-12, rtol=1e-11)
        central_scores[name] = normalized
    science_passed = all(value <= limits["fit_chi2_per_point_max"]
                         for member in selected for value in result[member].values())
    assert science_passed == report["science_passed"]
    result_text = json.dumps({"independent_scores": result, "postfit_central": central_scores, "points": len(ids),
                              "max_abs_network_vs_n3fit_chi2_per_point": n3fit_max_abs,
                              "science_passed": science_passed,
                              "covariance_method": "NumPy dense symmetric eigendecomposition"},
                             indent=2) + "\n"
    if args.output:
        with args.output.open("x") as output:
            output.write(result_text)
    print(result_text, end="")


if __name__ == "__main__":
    main()
