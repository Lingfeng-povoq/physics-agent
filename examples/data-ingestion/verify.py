"""Rebuild the HERA source mapping, covariance and chi2 using saved native arrays."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from scipy.linalg import solve
import yaml


def load_yaml(path):
    return yaml.load(path.read_bytes(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def publication(config, raw):
    source = config["source"]
    content = raw.read_bytes()
    if sha256(content).hexdigest() != source["sha256"]:
        raise ValueError("Publication file SHA-256 mismatch")
    text = content.decode("ascii")
    declaration = re.search(r"^\s*ColumnName\s*=\s*(.+)$", text, re.MULTILINE)
    columns = re.findall(r'"([^"]+)"', declaration[1])
    rows = [(number, line) for number, line in enumerate(text.splitlines(), 1)
            if re.match(r"^[+-]?\d", line)]
    numbers = np.loadtxt([line for _, line in rows])
    np.testing.assert_equal(numbers.shape, (source["rows"], len(columns)))
    return dict(zip(columns, numbers.T, strict=True)), np.array([n for n, _ in rows]), numbers


def commondata_values(folder, config, axis_names, expected_names, expected_types):
    dataset = config["observable"]["dataset"]
    setname, observable = dataset.rsplit("_", 1)
    metadata = load_yaml(folder / "metadata.yaml")
    (entry,) = [o for o in metadata["implemented_observables"] if o["observable_name"] == observable]
    names = [entry["data_central"], entry["kinematics"]["file"], *entry["data_uncertainties"]]
    if (metadata["setname"] != setname or entry["observable"]["units"] != ""
            or entry["kinematic_coverage"] != axis_names
            or entry["kinematics"]["variables"]["Q2"]["units"] != "$GeV^2$"):
        raise ValueError("CommonData has incorrect dataset identity, kinematic units or cross-section units")
    central, kin, unc = (load_yaml(folder / name) for name in names)
    np.testing.assert_equal(list(unc["definitions"]), expected_names)
    for index, (key, expected_type) in enumerate(zip(expected_names, expected_types, strict=True)):
        definition = unc["definitions"][key]
        expected_treatment = "ADD" if index == 0 else "MULT"
        if definition["type"] != expected_type or definition["treatment"] != expected_treatment:
            raise ValueError(f"Wrong CommonData uncertainty source mapping for {key}")
    if any(row[var][edge] is not None for row in kin["bins"] for var in axis_names for edge in ("min", "max")):
        raise ValueError("Unexpected edges for the published DIS point measurement")
    kine = [[row[name]["mid"] for name in axis_names] for row in kin["bins"]]
    errors = [[row[name] for name in expected_names] for row in unc["bins"]]
    return np.asarray(central["data_central"]), np.asarray(kine), np.asarray(errors), names


def quadratic(covariance, residuals):
    action = solve(covariance, residuals, assume_a="pos", check_finite=True)
    return np.einsum("ij,ij->j", residuals, action)


def agreement(actual, expected, tol, scale):
    np.testing.assert_allclose(actual, expected, rtol=tol[f"{scale}_rtol"],
                               atol=tol[f"{scale}_atol"], equal_nan=False)
    return float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))


def validate(config, tolerances, raw, published_mirror, rebuilt, registered_data,
             overlay_native, registered_native, output):
    source, obs, native = (config[key] for key in ("source", "observable", "native"))
    original, lines, raw_values = publication(config, raw)
    if published_mirror is not None:
        mirror = np.loadtxt(published_mirror, skiprows=1)
        np.testing.assert_array_equal(raw_values, mirror)
    axis_names = list(obs["kinematic_variables"])
    kine = np.stack([original[name] for name in axis_names], axis=-1)
    central = original[obs["central_column"]]
    errors = config["errors"]
    systematic = list(range(errors["correlated_first_index"],
                            errors["correlated_first_index"] + errors["correlated_count"]))
    corr_sources = [errors["correlated_prefix"] + str(i) for i in systematic] + list(errors["procedural"])
    sources = [errors["statistical"], errors["uncorrelated_systematic"], *corr_sources]
    expected_names = ["stat", *(f"sys_corr_{i}" for i in range(len(sources) - 1))]
    expected_types = ["UNCORR", "UNCORR", *(
        errors["shared_type_prefix"] + name for name in (
            *(errors["registered_correlated_prefix"] + str(i + 1) for i in range(len(systematic))),
            *errors["procedural"].values(),
        )
    )]
    pct = np.column_stack([original[name] for name in sources])
    absolute = pct / 100 * central[:, None]
    with (rebuilt / "points.csv").open(newline="") as stream:
        point_map = list(csv.DictReader(stream))
    np.testing.assert_equal([int(row["source_line"]) for row in point_map], lines)
    np.testing.assert_equal([int(row["point_id"]) for row in point_map], np.arange(len(lines)))
    np.testing.assert_equal([int(row["commondata_entry"]) for row in point_map], np.arange(1, len(lines) + 1))
    np.testing.assert_equal([[float(row[key]) for key in ("x", "Q2_GeV2", "y")] for row in point_map], kine)
    if any(row["table"] != source["table"] or int(row["table_id"]) != source["xfitter_index"]
           for row in point_map):
        raise ValueError("Source row map uses an unexpected publication identity")
    mapping = json.loads((rebuilt / "error-columns.json").read_text())
    for i, column in enumerate(mapping["columns"]):
        if column != {"key": expected_names[i], "source": sources[i], "correlation_type": expected_types[i],
                      "treatment": "ADD" if i == 0 else "MULT", "representation": "percent"}:
            raise ValueError(f"Wrong error source mapping for column {i}")
    if len(mapping["columns"]) != len(sources) or mapping["excluded_totals"] != errors["excluded_totals"]:
        raise ValueError("Error source manifest differs from the declared release")

    data_folder = rebuilt / "commondata" / obs["dataset"].rsplit("_", 1)[0]
    data_file_names, checks = {}, {}
    for label, folder in (("rebuilt", data_folder), ("registered", registered_data)):
        data, kinematics, converted, names = commondata_values(
            folder, config, axis_names, expected_names, expected_types,
        )
        np.testing.assert_array_equal(central, data)
        np.testing.assert_array_equal(kine, kinematics)
        checks[label + "_published_absolute_errors_max_abs"] = agreement(
            converted, absolute, tolerances, "commondata_abs_error",
        )
        data_file_names[label] = [folder / name for name in ("metadata.yaml", *names)]

    x, q2, y = kine.T
    y_kinematic = q2 / (x * obs["published_sqrt_s_GeV"] ** 2)
    # The source prints y with five significant digits and supplies a rounded beam energy.
    np.testing.assert_allclose(y, y_kinematic, rtol=5e-5, atol=5e-7)
    massless_w2 = q2 * (1 - x) / x
    ids = np.flatnonzero((q2 > native["q2_min_GeV2"]) & (massless_w2 > native["w2_massless_min_GeV2"]))
    if len(ids) != native["expected_cut_count"]:
        raise ValueError("Independent DIS cut count does not match the configured count")

    all_ids = np.arange(len(lines))
    members = np.arange(native["member_count"])
    records, arrays, summary = {}, {}, {}
    for label, comparison in (("rebuilt", overlay_native), ("registered", registered_native)):
        record = json.loads(comparison.read_text())
        prov, result = record["dataset"], record["comparisons"][native["pdf"]]
        t0_ref = prov["covariance"]["t0_reference"]
        expected_paths = data_file_names[label]
        expected_hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in expected_paths}
        stored_hashes = {Path(p["path"]).name: p["sha256"] for p in prov["dataset_files"]}
        if expected_hashes != stored_hashes or len(prov["dataset_files"]) != len(expected_paths):
            raise ValueError(f"{label} CommonData fingerprints disagree with the saved files")
        for axis in (prov["cuts"]["native_ids"], prov["cuts"]["selected_ids"],
                     prov["covariance"]["point_ids_each_axis"], t0_ref["point_ids"], result["point_ids"],
                     prov["fk_tables"][0]["retained_point_ids"],
                     record["pdf_inputs"][native["pdf"]]["native_prediction_point_ids"]):
            np.testing.assert_array_equal(axis, ids)
        np.testing.assert_array_equal(prov["fk_tables"][0]["original_point_ids"], all_ids)
        np.testing.assert_array_equal(result["member_ids"], members)
        np.testing.assert_array_equal(record["pdf_inputs"][native["pdf"]]["native_prediction_member_ids"], members)
        np.testing.assert_array_equal([row["point_id"] for row in record["point_mapping"]], ids)
        np.testing.assert_equal([row["commondata_entry"] for row in record["point_mapping"]], ids + 1)
        np.testing.assert_array_equal([[row["kinematics"][k] for k in axis_names]
                                      for row in record["point_mapping"]], kine[ids])
        np.testing.assert_array_equal(result["data"], central[ids])
        if (prov["dataset"] != obs["dataset"] or prov["data_unit"] != obs["unit"]
                or prov["theoryid"] != native["theoryid"] or prov["cfactors"] != native["cfactors"]
                or prov["fk_operation"] != native["operation"].upper()
                or t0_ref["name"] != native["t0_pdf"] or t0_ref["member"] != native["t0_member"]
                or prov["variant_requested"] != native["variant"]
                or prov["covariance"]["multiplicative_reference"] != "fixed t0"):
            raise ValueError(f"{label} native observable, theory or covariance settings disagree")
        predictions = np.array(result["predictions"])
        cov_native = np.array(result["covariance"])
        t0 = np.array(t0_ref["predictions"])
        checks[label + "_t0_vs_member0_max_abs"] = agreement(t0, predictions[:, 0], tolerances, "native_prediction")
        stat = absolute[ids, 0]
        mult = (pct[ids, 1:] * t0[:, None]) / 100
        uncor = mult[:, 0]
        signed = mult[:, 1:]
        independent_cov = np.diag(stat**2 + uncor**2) + signed @ signed.T
        checks[label + "_covariance_max_abs"] = agreement(cov_native, independent_cov, tolerances, "covariance")
        residuals = predictions - central[ids, None]
        chi = quadratic(independent_cov, residuals)
        all_results = result["groups"]["all"]
        observed_chi = [all_results["chi2_members"][str(i)] for i in members]
        checks[label + "_all_members_chi2_max_abs"] = agreement(chi, observed_chi, tolerances, "chi2")
        mean_chi = quadratic(independent_cov, residuals[:, 1:].mean(axis=1, keepdims=True))[0]
        checks[label + "_mean_prediction_chi2_max_abs"] = agreement(
            mean_chi, all_results["chi2_at_replica_mean_prediction"], tolerances, "chi2",
        )
        eigenvalues = np.linalg.eigvalsh(independent_cov)
        if eigenvalues[0] <= 0:
            raise ValueError("Independent experimental covariance is not positive definite")
        offdiag = independent_cov.copy()
        np.fill_diagonal(offdiag, 0)
        marginal_sigma = np.sqrt(np.diag(independent_cov))
        pdf_sigma = predictions[:, 1:].std(axis=1, ddof=native["replica_ddof"])
        checks[label + "_pdf_std_max_abs"] = agreement(
            pdf_sigma, [p["error"] for p in result["prediction_summaries"]],
            tolerances, "native_prediction",
        )
        summary[label] = {
            "chi2_member0": float(chi[0]), "chi2_member0_per_point": float(chi[0] / len(ids)),
            "native_chi2_member0": all_results["chi2_member0"],
            "mean_replica_chi2_per_point": float(chi[1:].mean() / len(ids)),
            "chi2_at_replica_mean_prediction_per_point": float(mean_chi / len(ids)),
            "minimum_eigenvalue": float(eigenvalues[0]), "matrix_rank": int(np.linalg.matrix_rank(independent_cov)),
            "maximum_absolute_offdiagonal": float(np.max(np.abs(offdiag))),
            "median_fractional_experimental_sigma": float(np.median(marginal_sigma / central[ids])),
            "median_fractional_pdf_sigma": float(np.median(pdf_sigma / predictions[:, 0])),
        }
        records[label] = (prov, record["pdf_inputs"][native["pdf"]])
        arrays[label] = dict(predictions=predictions, covariance=cov_native, covariance_independent=independent_cov,
                             t0=t0, residuals=residuals, chi2=chi, native_chi2=np.asarray(observed_chi),
                             experimental_sigma=marginal_sigma, pdf_sigma=pdf_sigma,
                             t0_stat=stat, t0_uncor=uncor, t0_signed_correlated=signed)

    prov_overlay, pdf_overlay = records["rebuilt"]
    prov_ref, pdf_ref = records["registered"]
    target_paths = {p["path"] for p in prov_overlay["dataset_files"]}
    reference_paths = {p["path"] for p in prov_ref["dataset_files"]}
    if (target_paths & reference_paths or prov_overlay["identity"] == prov_ref["identity"]
            or prov_overlay["fk_tables"] != prov_ref["fk_tables"] or pdf_overlay != pdf_ref):
        raise ValueError("Native loaders must use separate CommonData and identical FK and PDF inputs")
    for field, scale in (("predictions", "native_prediction"), ("covariance", "covariance"), ("chi2", "chi2"),
                         ("native_chi2", "chi2")):
        checks[f"overlay_vs_registered_{field}_max_abs"] = agreement(
            arrays["rebuilt"][field], arrays["registered"][field], tolerances, scale,
        )

    main_data = arrays["rebuilt"]
    perm = np.random.default_rng(config["validation"]["permutation_seed"]).permutation(len(ids))
    permuted = quadratic(main_data["covariance_independent"][np.ix_(perm, perm)], main_data["residuals"][perm])
    checks["simultaneous_point_permutation_chi2_max_abs"] = agreement(permuted, main_data["chi2"], tolerances, "chi2")
    checks["y_vs_massless_DIS_max_abs"] = float(np.max(np.abs(y - y_kinematic)))
    output.mkdir(parents=True)
    np.savez_compressed(
        output / "arrays.npz", point_ids=all_ids, kept_ids=ids, raw_lines=lines, kinematics=kine,
        kinematic_names=axis_names, member_ids=members, data=central, uncertainty_sources=sources,
        uncertainty_types=expected_types, errors_percent=pct, errors_absolute=absolute,
        **{f"{label}_{key}": arr for label, values in arrays.items() for key, arr in values.items()},
    )
    with (output / "checks.json").open("x") as stream:
        json.dump({"rows": len(lines), "cut_rows": len(ids), "members": len(members),
                   "correlated_sources": len(corr_sources), "unit": obs["unit"],
                   "plot_q2_GeV2": config["validation"]["plot_q2_GeV2"],
                   "summary": summary, "checks": checks}, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Verified {len(lines)} original rows, {len(ids)} cut rows and {len(members)} PDF members")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "tolerances", "raw", "rebuilt", "registered-data", "overlay-native",
                 "registered-native", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--published-mirror", type=Path)
    args = parser.parse_args()
    validate(json.loads(args.config.read_text()), json.loads(args.tolerances.read_text()), args.raw,
             args.published_mirror, args.rebuilt, args.registered_data,
             args.overlay_native, args.registered_native, args.output)


if __name__ == "__main__":
    main()
