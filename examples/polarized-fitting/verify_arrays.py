"""Replay independent arithmetic from the published evidence without n3fit or EKO."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import simpson


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("analysis", "publication", "study"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    study = json.loads(args.study.read_text())
    tol = study["tolerances"]
    values = json.loads((args.analysis / "network-validation.json").read_text())
    pub = json.loads((args.publication / "publication.json").read_text())
    with np.load(args.analysis / "inputs.npz") as inp:
        c = np.diag(inp["independent_variance"]) + inp["error_vectors"].T @ inp["error_vectors"]
        np.testing.assert_allclose(c, inp["native_covariance"],
                                   atol=tol["matrix_atol"], rtol=tol["matrix_rtol"])
        data, names = inp["data"], list(dict.fromkeys(inp["dataset"]))
    cholesky = np.linalg.cholesky(c)
    with np.load(args.publication / "publication.npz") as release:
        for row in values:
            i = row["replica"]
            with np.load(args.analysis / f"replica-{i}.npz") as item:
                y = np.concatenate([
                    item[f"{name}.operand0"][0] / item[f"{name}.operand1"][0]
                    if f"{name}.operand1" in item.files else item[f"{name}.operand0"][0]
                    for name in names
                ])
                np.testing.assert_allclose(y, item["data_prediction"], atol=tol["fk_arithmetic_atol"], rtol=0)
                mask, pseudo = item["train_mask"], item["pseudo"]
                pieces = [(take, pseudo) for take in [mask, ~mask]]
                pieces.append((np.full(len(mask), True), data))
                replay = []
                for take, target in pieces:
                    residual = (y - target)[take]
                    replay.append(float(residual @ np.linalg.solve(c[np.ix_(take, take)], residual) / len(residual)))
                np.testing.assert_allclose(replay, row["restored_chi2_per_point"], rtol=1e-12, atol=1e-12)
                tsr = (item["msr_xf"] / item["msr_x"]) @ item["msr_weights"]
                np.testing.assert_allclose(tsr[:2], item["targets"], rtol=0, atol=tol["tsr_native_atol"])
                for j, moment in enumerate(row["continuous_first_moments"]):
                    x, *xf = item[f"moment_{j:02d}"]
                    np.testing.assert_allclose(simpson(xf, x=np.log(x)), moment["first_moments"],
                                               rtol=1e-11, atol=1e-11)
                for constraint in row["constraint_diagnostics"]:
                    key = constraint["dataset"]
                    terms = item[f"{key}.terms"]
                    if constraint["operation"] == "SUBTRACT_ABS":
                        residual = terms[0] - abs(terms[1])
                    elif constraint["operation"] == "SUBTRACT_ABSPAIR":
                        residual = terms[0] + terms[1] - abs(terms[2] + terms[3])
                    else:
                        (residual,) = terms
                    np.testing.assert_array_equal(residual, item[f"{key}.residual"])
                assembled = np.concatenate([(release[f"preselection_{i}.{name}.delta_node"]
                                              + release[f"preselection_{i}.{name}.delta_off_node"])[0]
                                             for name in names])
                idx = study["replicas"].index(i)
                np.testing.assert_allclose(assembled, release["grid_minus_network"][idx],
                                           rtol=0, atol=tol["fk_arithmetic_atol"])
                assert np.max(np.abs(np.linalg.solve(cholesky, assembled))) < tol["fk_off_node_abs_whitened_max"]
        np.testing.assert_allclose(release["node_expected"], release["node_observed"],
                                   rtol=tol["grid_node_rtol"], atol=tol["grid_node_atol"])
        y = release["published_data_predictions"]
        np.testing.assert_allclose(y[0], y[1:].mean(axis=0), atol=tol["grid_node_atol"], rtol=0)
        assert release["release_error_to_original"].tolist() == [r for _, r in pub["member_mapping"]]
    print("Source covariance, DIS arithmetic, chi2, TSR, constraints, node/off-node and member mapping passed.")


if __name__ == "__main__":
    main()
