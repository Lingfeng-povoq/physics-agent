"""Independently rebuild data and replica covariances and solve the Future Test."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, solve_triangular
import yaml

from physics_agent.tools.dataset_comparison import ExperimentalData, MemberPredictions, compare_dataset
from physics_agent.tools.pdf_derived import Ensemble


def load_commondata(root, identity, contract):
    files = root / "commondata"
    for original in identity["commondata"]:
        local = files / Path(original["path"]).name
        if sha256(local.read_bytes()).hexdigest() != original["sha256"]:
            raise ValueError(f"Archived CommonData differs from the native input: {local.name}")
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    metadata = yaml.load((files / "metadata.yaml").read_bytes(), Loader=loader)
    _, name = contract["dataset_input"]["dataset"].rsplit("_", 1)
    (obs,) = [entry for entry in metadata["implemented_observables"] if entry["observable_name"] == name]
    variant = obs["variants"][contract["dataset_input"]["variant"]]
    entries = [(key, variant.get(key, obs[key])) for key in ("data_central", "data_uncertainties")]
    data = yaml.load((files / entries[0][1]).read_bytes(), Loader=loader)["data_central"]
    kin = yaml.load((files / obs["kinematics"]["file"]).read_bytes(), Loader=loader)["bins"]
    if obs["observable"]["units"] != "" or contract["unit"] != "1":
        raise ValueError("Expected the dimensionless reduced cross section")
    (unc_file,) = entries[1][1]
    errors = yaml.load((files / unc_file).read_bytes(), Loader=loader)
    kine = np.array([[row[k]["mid"] for k in ("x", "Q2", "y")] for row in kin])
    return np.array(data), kine, errors


def experiment_covariance(errors, ids):
    definitions = errors["definitions"]
    rows = [errors["bins"][int(i)] for i in ids]
    if any(definition["treatment"] not in {"ADD", "MULT"} for definition in definitions.values()):
        raise ValueError("Unexpected experimental error treatment")
    if any(definition["type"].startswith("THEORY") for definition in definitions.values()):
        raise ValueError("The evaluation includes a theory source in the experimental covariance")
    # All values are stored as signed absolute errors at the data centre.
    # Uncorrelated sources give diagonal variances, with other columns coherent across points.
    uncorr = [name for name, definition in definitions.items() if definition["type"] == "UNCORR"]
    corr = [name for name in definitions if name not in uncorr]
    uncorrelated = np.array([[row[key] for key in uncorr] for row in rows])
    correlated = np.array([[row[key] for key in corr] for row in rows])
    return np.diag(np.einsum("ij,ij->i", uncorrelated, uncorrelated)) + correlated @ correlated.T


def covariance_from_replicas(replica_predictions):
    centred = replica_predictions - replica_predictions.mean(axis=1, keepdims=True)
    return centred @ centred.T / (replica_predictions.shape[1] - 1)


def quadratic(covariance, residuals):
    lower = cholesky(covariance, lower=True, check_finite=True)
    whitened = solve_triangular(lower, residuals, lower=True, check_finite=True)
    return np.einsum("ij,ij->j", whitened, whitened)


def spectrum(covariance, positive_definite=False):
    eig = np.linalg.eigvalsh(covariance)
    cutoff = 8 * len(eig) * np.finfo(float).eps * abs(eig[-1])
    if (positive_definite and eig[0] <= 0) or eig[0] < -cutoff:
        raise ValueError("Unexpected negative/zero eigenvalue")
    symmetry = float(np.max(np.abs(covariance - covariance.T)))
    if symmetry > cutoff:
        raise ValueError("Covariance is not symmetric within roundoff")
    return {"min_eigenvalue": float(eig[0]), "max_eigenvalue": float(eig[-1]),
            "rank": int(np.count_nonzero(eig > cutoff)), "rank_cutoff": float(cutoff),
            "trace": float(np.trace(covariance)), "max_asymmetry": symmetry}


def matrix_error(actual, expected, limit):
    scale = max(np.max(np.abs(np.diag(actual))), np.max(np.abs(np.diag(expected))))
    diff = np.max(np.abs(actual - expected))
    if not scale or not diff / scale <= limit:
        raise ValueError("Covariance differs beyond the predetermined tolerance")
    return {"absolute": float(diff), "scaled": float(diff / scale)}


def wrong_axis_check(dataset_key, ids, data, cov, prediction, members):
    evidence = {}
    experiment = ExperimentalData(dataset_key, ids, data, ids, cov, "data-centred experimental")
    ensemble = Ensemble("released replicas", len(members), "replicas")
    wrong_ids = ids.copy()
    wrong_ids[-1] = int(ids.max()) + 1
    bad = MemberPredictions(dataset_key, ensemble, wrong_ids, members, prediction)
    for label, invoke in (
        ("prediction", lambda: compare_dataset(experiment, bad)),
        ("covariance", lambda: ExperimentalData(dataset_key, ids, data, wrong_ids, cov, "wrong axis")),
    ):
        try:
            invoke()
        except ValueError as exc:
            if "point IDs" not in str(exc):
                raise
            evidence[label] = str(exc)
        else:
            raise ValueError(f"Mismatched {label} point identity was accepted")
    return evidence


def verify(root, native, identity, memberships, contract):
    ids = np.array(contract["selection"]["point_ids"])
    cfg = contract["statistics"]
    chi_tol = dict(atol=cfg["chi2_atol"], rtol=cfg["chi2_rtol"])
    matrix_tol = cfg["matrix_max_difference_over_max_diagonal"]
    np.testing.assert_array_equal(ids, native["point_ids"])
    np.testing.assert_array_equal(ids, memberships["target"]["point_ids"])
    central, kine, errors = load_commondata(root, identity, contract)
    np.testing.assert_array_equal(native["original_ids"], np.arange(len(central)))
    np.testing.assert_array_equal(native["kinematics"], kine)
    np.testing.assert_array_equal(native["data"], central[ids])
    archived_path = root / "fit-cards" / Path(memberships["target"]["filtered_data"]["path"]).name
    if sha256(archived_path.read_bytes()).hexdigest() != memberships["target"]["filtered_data"]["sha256"]:
        raise ValueError("Evaluation DATA file differs from the PreLHC fit archive")
    historical = np.loadtxt(archived_path, skiprows=1, usecols=(0, 2, 3, 4, 5))
    np.testing.assert_array_equal(historical[:, 0], np.arange(1, len(ids) + 1))
    np.testing.assert_array_equal(historical[:, 1:4], kine[ids])
    np.testing.assert_array_equal(historical[:, 4], central[ids])
    cov_exp = experiment_covariance(errors, ids)
    cov_checks = {"experimental_matrix_from_uncertainties": matrix_error(
        native["covariance_exp"], cov_exp, matrix_tol,
    )}
    perm = np.random.default_rng(cfg["permutation_seed"]).permutation(len(ids))
    summary = {"points": len(ids), "original_points": len(central), "archived_fit_values_and_kinematics_exact": True,
               "covariance_experimental": spectrum(cov_exp, True),
               "roles": {}, "matrix_agreement": cov_checks}
    for role in contract["fits"]:
        members = native[f"{role}_member_ids"]
        asset = memberships["fits"][role]
        np.testing.assert_array_equal(members, np.arange(asset["grid_metadata"]["NumMembers"]))
        np.testing.assert_array_equal(members, identity["pdf"][role]["member_ids"])
        np.testing.assert_array_equal(ids, identity["pdf"][role]["selected_point_ids"])
        prediction = native[f"{role}_predictions"]
        np.testing.assert_equal(prediction.shape, (len(ids), len(members)))
        centre = prediction[:, 0]
        np.testing.assert_array_equal(centre, native[f"{role}_central"])
        replicas = prediction[:, 1:]
        mean = replicas.mean(axis=1)
        covariance_pdf = covariance_from_replicas(replicas)
        covariance_total = cov_exp + covariance_pdf
        cov_checks[f"{role}_pdf"] = matrix_error(native[f"{role}_covariance_pdf"], covariance_pdf, matrix_tol)
        cov_checks[f"{role}_total"] = matrix_error(native[f"{role}_covariance_tot"], covariance_total, matrix_tol)
        cov_checks[f"{role}_total_closure"] = matrix_error(
            native[f"{role}_covariance_tot"], native["covariance_exp"] + native[f"{role}_covariance_pdf"], matrix_tol,
        )
        pdf_spectrum = spectrum(covariance_pdf)
        native_pdf_spectrum = spectrum(native[f"{role}_covariance_pdf"])
        max_rank = len(members) - 2
        if max(pdf_spectrum["rank"], native_pdf_spectrum["rank"]) > max_rank:
            raise ValueError("Replica covariance rank exceeds N−1")
        residuals = np.column_stack((centre - central[ids], mean - central[ids]))
        experimental = quadratic(cov_exp, residuals)
        total = quadratic(covariance_total, residuals)
        np.testing.assert_allclose([experimental[0], total[0]], native[f"{role}_chi2_native"], **chi_tol)
        permuted_exp = quadratic(cov_exp[np.ix_(perm, perm)], residuals[perm])
        permuted_tot = quadratic(covariance_total[np.ix_(perm, perm)], residuals[perm])
        np.testing.assert_allclose(permuted_exp, experimental, **chi_tol)
        np.testing.assert_allclose(permuted_tot, total, **chi_tol)
        # The disconnected replica subsets are within each set only.
        halves = []
        replica_ids = members[1:]
        midpoint = len(replica_ids) // 2
        for subset in (replica_ids[:midpoint], replica_ids[midpoint:]):
            sample = covariance_from_replicas(prediction[:, subset])
            half_score = quadratic(cov_exp + sample, residuals[:, :1])[0]
            halves.append({"first_member": int(subset[0]), "last_member": int(subset[-1]), "members": len(subset),
                           "chi2_total_per_point": float(half_score / len(ids)),
                           "trace_fraction_of_full": float(np.trace(sample) / np.trace(covariance_pdf)),
                           "median_pdf_sigma": float(np.median(np.sqrt(np.diag(sample))))})
        summary["roles"][role] = {
            "fit": asset["fit"], "participation": asset["role"], "members": len(members),
            "chi2": {"experiment_member0": float(experimental[0]), "total_member0": float(total[0]),
                     "experiment_replica_mean": float(experimental[1]), "total_replica_mean": float(total[1])},
            "native_chi2_max_abs": float(np.max(np.abs([experimental[0], total[0]] - native[f"{role}_chi2_native"]))),
            "permutation_chi2_max_abs": float(max(np.max(np.abs(experimental - permuted_exp)),
                                                   np.max(np.abs(total - permuted_tot)))),
            "covariance_pdf": pdf_spectrum, "covariance_total": spectrum(covariance_total, True),
            "median_pdf_sigma": float(np.median(np.sqrt(np.diag(covariance_pdf)))),
            "max_abs_member0_minus_mean": float(np.max(np.abs(centre - mean))),
            "finite_members": halves,
        }
    first = native["past_predictions"]
    summary["wrong_axis_rejected"] = wrong_axis_check(
        identity["dataset"], ids, central[ids], cov_exp, first, native["past_member_ids"],
    )
    change = native["future_central"] - native["past_central"]
    summary["centre_change"] = {"rms": float(np.sqrt(np.mean(change**2))), "max_abs": float(np.max(np.abs(change))),
                                "point_at_max_abs": int(ids[np.argmax(np.abs(change))])}
    return summary


def save_point_table(path, native):
    ids = native["point_ids"]
    columns = {
        "point_id": ids, "commondata_entry": ids + 1, "cut_position": np.arange(len(ids)),
        **dict(zip(("x", "Q2_GeV2", "y"), native["kinematics"][ids].T, strict=True)),
        "experiment": native["data"], "experiment_sigma_marginal": np.sqrt(np.diag(native["covariance_exp"])),
    }
    for role in ("past", "future"):
        central = native[f"{role}_central"]
        columns.update({
            f"{role}_member0": central,
            f"{role}_replica_mean": native[f"{role}_predictions"][:, 1:].mean(axis=1),
            f"{role}_pdf_sigma_ddof1": np.sqrt(np.diag(native[f"{role}_covariance_pdf"])),
            f"{role}_theory_minus_data": central - native["data"],
        })
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "native", "contract", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--points-output", type=Path)
    args = parser.parse_args()
    contract = json.loads(args.contract.read_text())
    identity = json.loads((args.native / "native-identity.json").read_text())
    memberships = json.loads((args.inputs / "training-membership.json").read_text())
    with np.load(args.native / "native.npz") as native:
        result = verify(args.inputs, native, identity, memberships, contract)
        if args.points_output is not None:
            save_point_table(args.points_output, native)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Independently verified {result['points']} points and both complete member ensembles")


if __name__ == "__main__":
    main()
