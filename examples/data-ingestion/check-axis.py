"""Exercise the shared comparison's point-identity checks with real native arrays."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from physics_agent.tools.dataset_comparison import ExperimentalData, MemberPredictions, compare_dataset
from physics_agent.tools.pdf_derived import Ensemble


def check_axis(config, comparison):
    native = config["native"]
    result = json.loads(comparison.read_text())["comparisons"][native["pdf"]]
    ids = np.array(result["point_ids"])
    members = result["member_ids"]
    values, covariance, predictions = (np.array(result[name]) for name in ("data", "covariance", "predictions"))
    ensemble = Ensemble(**result["ensemble"])
    label = result["covariance_label"]
    identity = result["dataset_identity"]
    experimental = ExperimentalData(identity, ids, values, ids, covariance, label)
    prediction = MemberPredictions(identity, ensemble, ids, members, predictions)

    perm = np.random.default_rng(config["validation"]["permutation_seed"]).permutation(len(ids))
    pi = ids[perm]
    perm_exp = ExperimentalData(identity, pi, values[perm], pi, covariance[np.ix_(perm, perm)], label)
    perm_pred = MemberPredictions(identity, ensemble, pi, members, predictions[perm])
    chi = compare_dataset(perm_exp, perm_pred, replica_ddof=native["replica_ddof"])["groups"]["all"]["chi2_members"]
    expected = [result["groups"]["all"]["chi2_members"][str(i)] for i in members]
    np.testing.assert_allclose(list(chi.values()), expected, rtol=2e-13, atol=2e-10)

    wrong = ids.copy()
    wrong[-1] = config["source"]["rows"]
    bad_pred = replace(prediction, point_ids=wrong)
    other_dataset = replace(prediction, dataset_identity="unrelated-release")
    checks = {}
    for key, action, substring in (
        ("wrong_point_id", lambda: compare_dataset(experimental, bad_pred), "point IDs"),
        ("wrong_covariance_id", lambda: replace(experimental, covariance_ids=wrong), "point IDs"),
        ("wrong_dataset_identity", lambda: compare_dataset(experimental, other_dataset), "identities"),
    ):
        try:
            action()
        except ValueError as exc:
            if substring.lower() not in str(exc).lower():
                raise
            checks[key] = str(exc)
        else:
            raise ValueError(f"Comparison accepted {key}")
    return {"simultaneous_point_permutation_max_abs": float(np.max(np.abs(np.asarray(list(chi.values())) - expected))),
            "fail_closed": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "comparison", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = check_axis(json.loads(args.config.read_text()), args.comparison)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
