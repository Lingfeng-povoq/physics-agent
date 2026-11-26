"""Verify saved joint-comparison results against frozen P03 and raw CommonData."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ruamel.yaml import YAML


def read(path):
    return json.loads(path.read_text())


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual, expected, tolerance, name):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape:
        raise ValueError(f"{name}: {actual.shape} versus {expected.shape}")
    np.testing.assert_allclose(actual, expected, **tolerance, err_msg=name, equal_nan=False)
    return float(np.max(np.abs(actual - expected)))


def raw_experimental_covariance(root, public, result, t0):
    """Independent source-by-source sum using YAML absolute MULT shifts."""
    parser = YAML(typ="safe")
    n = len(t0)
    covariance, measured, stat = np.zeros((n, n)), np.empty(n), np.empty(n)
    shared = {name: np.zeros(n) for name in public["shared_experimental_uncertainty_types"]}
    excluded = tuple(public["exclude_uncertainty_type_prefixes"])
    source_counts = {}
    for dataset in result["datasets"]:
        name = dataset["registered_dataset"]
        records = [x for x in dataset["dataset_files"] if "data_" in Path(x["path"]).name
                   or "uncertainties_" in Path(x["path"]).name]
        files = {}
        for record in records:
            recorded = Path(record["path"])
            raw_path = root / "commondata" / recorded.parent.name / recorded.name
            assert file_hash(raw_path) == record["sha256"], raw_path
            files[recorded.name.split("_", 1)[0]] = parser.load(raw_path)
        selected = [(i, point) for i, (ds, point) in enumerate(public["axes"]["points"]) if ds == name]
        positions, points = map(list, zip(*selected, strict=True))
        central = np.asarray(files["data"]["data_central"])[points]
        measured[positions] = central
        retained, removed = {}, {}
        for source, definition in files["uncertainties"]["definitions"].items():
            kind, treatment = definition["type"], definition["treatment"]
            if kind == "SKIP" or kind.startswith(excluded):
                removed[source] = kind
                continue
            retained[source] = kind
            shift = np.asarray([files["uncertainties"]["bins"][i][source] for i in points], dtype=float)
            if treatment == "MULT":
                # The raw YAML gives an absolute shift at the measured central value.
                # CommonData uses 100 * shift / data, so the t0 shift is shift * t0 / data.
                shift *= t0[positions] / central
            elif treatment != "ADD":
                raise ValueError(f"Unsupported raw uncertainty treatment: {definition}")
            if source == "stat":
                assert kind == "UNCORR" and treatment == "ADD"
                stat[positions] = shift
            if kind == "UNCORR":
                covariance[positions, positions] += shift**2
            elif kind == "CORR":
                covariance[np.ix_(positions, positions)] += np.outer(shift, shift)
            elif kind in shared:
                shared[kind][positions] = shift
            else:
                raise ValueError(f"Unclassified raw source: {source}, {definition}")
        raw_counts = sorted(v for k, v in retained.items() if k != "stat")
        native_sources = dataset["error_sources"]["systematics"]
        assert raw_counts == sorted(s["type"] for s in native_sources if s["retained"])
        assert sorted(removed.values()) == sorted(s["type"] for s in native_sources if not s["retained"])
        source_counts[name] = {"statistical": "retained", "systematics_retained": len(raw_counts),
                               "systematics_excluded": len(removed)}
    for shift in shared.values():
        covariance += np.outer(shift, shift)
    return covariance, measured, stat, shared, source_counts


def chi2(covariance, residuals):
    # Residuals are point-major. No calls to project or validphys solvers.
    return np.einsum("ij,ij->j", residuals, np.linalg.solve(covariance, residuals))


def group_results(comparison, result, covariance, precision):
    residuals = np.asarray(comparison["predictions"]) - np.asarray(result["data"])[:, None]
    axis_index = {key: i for i, key in enumerate(result["point_ids"])}
    members = comparison["member_ids"]
    recomputed, differences = {}, {}
    for name, group in comparison["groups"].items():
        idx = [axis_index[key] for key in group["point_ids"]]
        block, residual = covariance[np.ix_(idx, idx)], residuals[idx, :]
        values = chi2(block, residual)
        saved = [group["chi2_members"][str(member)] for member in members]
        checks = {"all_member_chi2_max_abs": close(values, saved, precision["chi2"], name)}
        close(saved[0] / len(idx), group["chi2_member0_per_point"], precision["chi2_per_point"], name)
        summary = group["chi2_member_summary"]
        if comparison["ensemble"]["error_type"] == "replicas":
            close(values[1:].mean(), summary["central"], precision["chi2"], "mean of replica chi2")
            mean_chi = chi2(block, residual[:, 1:].mean(axis=1, keepdims=True))[0]
            close(mean_chi, group["chi2_at_replica_mean_prediction"], precision["chi2"], "chi2 of replica mean")
        else:
            assert group["chi2_at_replica_mean_prediction"] is None
            close(values[0], summary["central"], precision["chi2"], "Hessian central")
        recomputed[name], differences[name] = values, checks
    return recomputed, differences


def plot(output, baseline, multi, public, covariance):
    fig, axes = plt.subplots(1, len(baseline["datasets"]), figsize=(10, 4.6), sharey=True)
    y = np.asarray(baseline["data"])
    primary = public["pdf"]
    (secondary,) = (name for name in multi["comparisons"] if name != primary)
    members = public["axes"]["members"]
    primary_predictions = np.asarray(baseline["comparisons"][primary]["predictions"])
    secondary_predictions = np.asarray(multi["comparisons"][secondary]["predictions"])
    styles = [("o", "#00768a"), ("s", "#bf4a24")]
    for ax, dataset in zip(axes, baseline["datasets"], strict=True):
        indices = [i for i, point in enumerate(baseline["point_mapping"])
                   if point["dataset_group"] == dataset["group"]]
        point_ids = [baseline["point_mapping"][i]["point_id"] for i in indices]
        ticks = np.arange(len(indices))
        ax.errorbar(ticks, y[indices], yerr=np.sqrt(np.diag(covariance)[indices]), fmt=".",
                    color="#202a33", capsize=3, label="Data ± marginal experimental SD")
        for member, (marker, color) in zip(members, styles, strict=True):
            ax.plot(ticks + (-0.11 if member == 0 else 0.11), primary_predictions[indices, member],
                    marker=marker, linestyle="none", markersize=5, markerfacecolor="none",
                    color=color, label=f"NNPDF4.0 m{member}")
        ax.plot(ticks + 0.2, secondary_predictions[indices, 0], "x", color="#734883",
                markersize=5, label="NNPDF3.1 Hessian m0")
        ax.set_xticks(ticks, point_ids)
        ax.set_title(f"SLAC {dataset['group']} target", loc="left", fontweight="bold")
        ax.set_xlabel("Original zero-based point ID")
        ax.grid(axis="y", alpha=0.23)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(r"$F_2$ (dimensionless)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    fig.savefig(output / "data-theory.svg", bbox_inches="tight")
    fig.savefig(output / "data-theory.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5.6), layout="constrained")
    sigma = np.sqrt(np.diag(covariance))
    corr = covariance / np.outer(sigma, sigma)
    image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    split = len(baseline["datasets"][0]["cuts"]["selected_ids"])
    ax.axvline(split - 0.5, c="black", lw=0.8)
    ax.axhline(split - 0.5, c="black", lw=0.8)
    labels = [f"{p['dataset_group']} {p['point_id']}" for p in baseline["point_mapping"]]
    ticks = np.arange(len(labels))
    ax.set_xticks(ticks, labels, rotation=90, fontsize=8)
    ax.set_yticks(ticks, labels, fontsize=8)
    ax.set_title("Fixed experimental $t_0$ correlation")
    fig.colorbar(image, ax=ax, shrink=0.82, label=r"$C_{ij}/\sqrt{C_{ii}C_{jj}}$")
    fig.savefig(output / "correlation.svg", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single", type=Path, required=True)
    parser.add_argument("--multi", type=Path, required=True)
    parser.add_argument("--public-inputs", type=Path, required=True)
    parser.add_argument("--precision", type=Path, required=True)
    parser.add_argument("--asset-manifest", type=Path, help="relative-path SHA-256 map for unbundled FK files")
    parser.add_argument("--reference", type=Path, required=True, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline, multi = read(args.single / "comparison.json"), read(args.multi / "comparison.json")
    public, precision = read(args.public_inputs / "analysis.json"), read(args.precision)
    axes = public["axes"]
    assets = {} if args.asset_manifest is None else read(args.asset_manifest)
    assert axes["points"] == [[p["dataset"], p["point_id"]] for p in baseline["point_mapping"]]
    assert all(p["point_id"] + 1 == p["commondata_entry"] for p in baseline["point_mapping"])
    assert len(set(baseline["point_ids"])) == len(axes["points"])
    assert baseline["point_ids"] == [p["key"] for p in baseline["point_mapping"]]
    assert baseline["covariance_provenance"]["point_ids_each_axis"] == baseline["point_ids"]
    assert baseline["covariance_provenance"]["point_units_each_axis"] == [public["definitions"]["unit"]] * len(axes["points"])
    assert baseline["theoryid"] == public["theory_id"]
    for dataset, expected_weight in zip(baseline["datasets"], public["dataset_weights"], strict=True):
        assert dataset["variant"] == public["definitions"]["variant"]
        assert dataset["cfactors"] == public["cfactors"] and dataset["weight"] == expected_weight
        assert dataset["cuts"]["native_policy"] == "nocuts"
        assert dataset["cuts"]["native_ids"] == list(range(dataset["cuts"]["original_count"]))
        (fk,) = dataset["fk_tables"]
        assert set(fk["retained_point_ids"]) == set(dataset["cuts"]["selected_ids"])
        for record in fk["fk_files"]:
            recorded = Path(record["path"])
            expected_fk = args.public_inputs / "theories" / f"theory_{public['theory_id']}" / "fastkernel" / recorded.name
            if expected_fk.is_file():
                assert file_hash(expected_fk) == record["sha256"]
            elif args.asset_manifest is not None:
                assert assets[expected_fk.relative_to(args.public_inputs).as_posix()] == record["sha256"]
            else:
                raise FileNotFoundError(expected_fk)

    primary = public["pdf"]
    assert list(baseline["comparisons"]) == [primary]
    compared = baseline["comparisons"][primary]
    covariance = np.asarray(baseline["covariance"])
    measured = np.asarray(baseline["data"])
    at0 = baseline["covariance_provenance"]["t0_reference"]
    assert (at0["pdf"], at0["member"]) == (primary, public["t0_member"])
    assert at0["ensemble_identity"] == compared["ensemble"]["identity"]
    t0 = np.asarray(at0["predictions"])
    member_columns = [compared["member_ids"].index(m) for m in axes["members"]]
    prediction = np.asarray(compared["predictions"])[:, member_columns].T
    np.testing.assert_array_equal(t0, prediction[axes["members"].index(at0["member"])])

    raw_cov, raw_y, stat, raw_shared, sources = raw_experimental_covariance(
        args.public_inputs, public, baseline, t0)
    source_names = public["shared_experimental_uncertainty_types"]
    native_shared = baseline["covariance_provenance"]["shared_source_vectors"]
    assert set(native_shared) == set(raw_shared) == set(source_names)
    shared = np.asarray([native_shared[name] for name in source_names])
    raw_vectors = np.asarray([raw_shared[name] for name in source_names])
    checks = {
        "raw_data": close(measured, raw_y, precision["data"], "raw data"),
        "raw_covariance": close(covariance, raw_cov, precision["covariance"], "raw covariance"),
        "raw_shared_source_vectors": close(shared, raw_vectors, precision["cross_source_vectors"], "raw shared sources"),
        "raw_source_counts": sources,
    }
    joint_label, *dataset_labels = axes["blocks"]
    left, right = [[i for i, point in enumerate(baseline["point_mapping"]) if point["dataset_group"] == name]
                   for name in dataset_labels]
    cross = covariance[np.ix_(left, right)]
    contributions = {name: np.outer(v[left], v[right]) for name, v in raw_shared.items()}
    assert all(np.any(block) for block in contributions.values()) and np.any(cross)
    checks["cross_block_sum"] = close(cross, sum(contributions.values()), precision["cross_covariance"], "cross block sum")
    checks["cross_block"] = {
        "nonzero_cells": int(np.count_nonzero(cross)), "max_abs": float(np.max(abs(cross))),
        "source_max_abs": {name: float(np.max(abs(block))) for name, block in contributions.items()},
    }
    numpy_chi, checks["independent_chi2"] = group_results(compared, baseline, covariance, precision)
    order = ["all", *dataset_labels]
    values = np.column_stack([[compared["groups"][name]["chi2_members"][str(m)] for m in axes["members"]]
                              for name in order])
    counts = [compared["groups"][name]["npoints"] for name in order]
    residual = np.asarray(compared["predictions"]) - measured[:, None]
    perm = np.r_[np.arange(0, len(measured), 2), np.arange(1, len(measured), 2)]
    perm_difference = chi2(covariance[np.ix_(perm, perm)], residual[perm]) - numpy_chi["all"]
    checks["permutation_vs_zero"] = close(perm_difference, np.zeros_like(perm_difference),
                                          precision["permutation_difference"], "permutation difference")
    diagnostic = covariance.copy()
    diagnostic[np.ix_(left, right)] = diagnostic[np.ix_(right, left)] = 0
    uncorrelated_chi = chi2(diagnostic, residual)
    close(uncorrelated_chi, sum(numpy_chi[name] for name in dataset_labels), precision["chi2"],
          "block-diagonal diagnostic equals sum of marginal scores")
    assert np.all(np.abs(uncorrelated_chi[member_columns] - values[:, 0]) > precision["chi2"]["atol"])
    checks["zero_cross_block_diagnostic"] = {
        "members": axes["members"], "chi2": uncorrelated_chi[member_columns].tolist(),
        "difference_from_joint": (uncorrelated_chi[member_columns] - values[:, 0]).tolist(),
    }
    quantities = {
        "data": measured, "predictions": prediction, "covariance": covariance, "cross_covariance": cross,
        "cross_source_vectors": shared, "chi2": values, "chi2_per_point": values / counts,
        "permutation_difference": perm_difference[member_columns],
    }
    checks["frozen_comparison"] = {}
    for path in args.reference:
        frozen = read(path)
        assert frozen["axes"] == axes and frozen["definitions"] == public["definitions"]
        checks["frozen_comparison"][path.name] = {
            "sha256": file_hash(path), "max_abs_by_quantity": {
                name: close(actual, frozen["results"][name], precision[name], f"{path.name} {name}")
                for name, actual in quantities.items()}}
    assert joint_label == "joint"

    assert len(multi["comparisons"]) == 2
    assert list(multi["comparisons"])[0] == primary
    (secondary,) = (name for name in multi["comparisons"] if name != primary)
    assert multi["point_mapping"] == baseline["point_mapping"]
    assert multi["covariance_provenance"]["t0_reference"]["predictions"] == at0["predictions"]
    np.testing.assert_array_equal(multi["covariance"], covariance)
    matrix_hash = hashlib.sha256(np.asarray(covariance, dtype="<f8", order="C").tobytes()).hexdigest()
    assert multi["covariance_provenance"]["sha256"] == baseline["covariance_provenance"]["sha256"] == matrix_hash
    assert multi["comparisons"][primary] == compared
    inputs = multi["pdf_inputs"]
    checks["multi_pdf"] = {}
    arrays = {"point_keys": np.asarray(baseline["point_ids"]), "raw_covariance": raw_cov, "raw_stat": stat,
              "t0": t0, "source_names": np.asarray(source_names), "permutation": perm,
              "zero_cross_block_chi2_all_members": uncorrelated_chi, **quantities}
    for name, result in multi["comparisons"].items():
        assert result["covariance_sha256"] == matrix_hash
        assert inputs[name]["name"] == name
        assert list(map(int, inputs[name]["member_sha256"])) == result["member_ids"]
        assert all(axis["member_ids"] == result["member_ids"] for axis in inputs[name]["native_prediction_axes"])
        # This compatibility check uses only the metadata carried by the two real releases.
        metadata = inputs[name]["set_metadata"]
        theory = baseline["datasets"][0]["theory"]
        expected_metadata = {"OrderQCD": theory["PTO"], "MCharm": theory["mc"],
                             "MBottom": theory["mb"], "MTop": theory["mt"],
                             "NumFlavors": theory["MaxNfPdf"], "Particle": 2212}
        actual_metadata = {key: type(expected)(metadata[key]) for key, expected in expected_metadata.items()}
        assert actual_metadata == expected_metadata and metadata["FlavorScheme"] == "variable", name
        alpha_s = float(metadata["AlphaS_MZ"])
        if name == primary:
            # The P03 frozen grid's actual info field is authoritative for its identity.
            assert inputs[name]["set_sha256"] == at0["pdf_input"]["set_sha256"]
        else:
            assert alpha_s == theory["alphas"]
        assert all(float(metadata["QMin"]) <= fk["Q0_GeV"] <= float(metadata["QMax"])
                   and float(metadata["XMin"]) <= fk["x_grid_min"] <= fk["x_grid_max"] <= float(metadata["XMax"])
                   for dataset in baseline["datasets"] for fk in dataset["fk_tables"])
        recalculated, delta = group_results(result, multi, covariance, precision)
        checks["multi_pdf"][name] = {
            "members": len(result["member_ids"]), "ensemble_identity": result["ensemble"]["identity"],
            "error_type": result["ensemble"]["error_type"], "covariance_sha256": matrix_hash,
            "theory_compatibility_metadata": {**actual_metadata, "FlavorScheme": metadata["FlavorScheme"],
                                              "AlphaS_MZ_PDF": alpha_s, "AlphaS_MZ_theory": theory["alphas"]},
            "independent_group_checks": delta,
            "member0_chi2": {group: float(v[0]) for group, v in recalculated.items()},
        }
        arrays[f"prediction__{name}"] = np.asarray(result["predictions"])
        arrays[f"member_ids__{name}"] = np.asarray(result["member_ids"])
        arrays[f"chi2__{name}"] = np.column_stack([recalculated[group] for group in order])
    assert compared["ensemble"]["error_type"] == "replicas"
    assert multi["comparisons"][secondary]["ensemble"]["error_type"] == "symmhessian"
    assert multi["comparisons"][secondary]["ensemble"]["identity"] != compared["ensemble"]["identity"]
    assert np.any(arrays[f"prediction__{secondary}"] != arrays[f"prediction__{primary}"])
    checks["primary_statistics"] = {
        "point_counts": counts, "members": axes["members"], "group_order": axes["blocks"],
        "chi2": values.tolist(), "chi2_per_point": (values / counts).tolist(),
        "chi2_at_replica_mean_prediction": compared["groups"]["all"]["chi2_at_replica_mean_prediction"],
        "mean_of_replica_chi2": compared["groups"]["all"]["chi2_member_summary"]["central"],
    }
    checks["covariance_condition_number"] = float(np.linalg.cond(covariance))
    checks["status"] = "passed"
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output / "arrays.npz", **arrays)
    plot(args.output, baseline, multi, public, covariance)
    (args.output / "validation.json").write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n")
    print(json.dumps(checks, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
