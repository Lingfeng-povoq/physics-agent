"""Validate and summarize the HERA, gluon and luminosity member arrays."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from physics_agent.tools.pdf_statistics import summarize_members


def load_arrays(path):
    with np.load(path) as archive:
        return dict(archive)


def save_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary(values):
    stats = summarize_members(values, "replicas", replica_ddof=1)
    central = stats["member0"]
    sigma = stats["error"]
    low, high = np.quantile(values[1:], [0.16, 0.84])
    return {
        "member0": central, "replica_mean": stats["central"], "sigma": sigma,
        "relative_pct": 100 * sigma / central if central > 1e-10 else None,
        "q16": low, "q84": high, "negative_error_replicas": int(np.count_nonzero(values[1:] < 0)),
        "sigma_first50": np.std(values[1:51], ddof=1),
        "sigma_last50": np.std(values[51:], ddof=1),
    }


def pair(past, future):
    stats = [summary(row) for row in (past, future)]
    a, b = stats
    halves = [v / u for u in (a["sigma_first50"], a["sigma_last50"])
              for v in (b["sigma_first50"], b["sigma_last50"])] if a["sigma"] > 0 else []
    return {
        **{f"{role}_{k}": v for role, row in zip(("past", "future"), stats, strict=True)
           for k, v in row.items()},
        "centre_ratio": b["member0"] / a["member0"] if a["member0"] > 1e-10 and b["member0"] > 1e-10 else None,
        "sigma_ratio": b["sigma"] / a["sigma"] if a["sigma"] > 0 else None,
        "relative_sigma_ratio": b["relative_pct"] / a["relative_pct"]
        if a["relative_pct"] and b["relative_pct"] is not None else None,
        "sigma_ratio_half_min": min(halves) if halves else None,
        "sigma_ratio_half_max": max(halves) if halves else None,
    }


def validate(cfg, arrays):
    reference_mass = arrays["reference_mass_GeV"]
    masses = arrays["mass_GeV"]
    values = arrays["luminosity"]
    indices = np.searchsorted(masses, reference_mass)
    np.testing.assert_array_equal(masses[indices], reference_mass)
    measured = values[indices]
    norm = np.max(np.abs(measured), axis=1)
    checks = {"reference_mass_GeV": reference_mass.tolist()}
    for label, reference in [("independent", arrays["refined"]), ("gauss_refinement", arrays["reference"])]:
        right = measured if label == "independent" else arrays["refined"]
        errors = np.max(np.abs(reference - right), axis=1) / norm
        np.testing.assert_array_less(errors, cfg["validation"]["independent_scaled_atol"])
        checks[f"{label}_max_scaled"] = errors.tolist()
    ii = np.searchsorted(masses, arrays["anchors_GeV"])
    np.testing.assert_array_equal(masses[ii], arrays["anchors_GeV"])
    selected = values[ii]
    err = np.max(np.abs(arrays["bands"].sum(axis=1) - selected), axis=1) / np.max(np.abs(selected), axis=1)
    np.testing.assert_array_less(err, cfg["validation"]["partition_scaled_atol"])
    checks["partition_closure_max_scaled"] = err.tolist()
    checks["production_quadrature_estimate_max_scaled"] = float(np.max(
        arrays["quad_errors"] / np.max(np.abs(values), axis=1, keepdims=True)
    ))
    return checks


def quadratic(residual, covariance):
    white = np.linalg.solve(np.linalg.cholesky(covariance), residual)
    return float(white @ white)


def hera_rows(cfg, prior, results, published_checks, membership):
    fixed = cfg["hera"]
    ids = prior["point_ids"]
    np.testing.assert_array_equal(ids, np.arange(fixed["point_range"][0], fixed["point_range"][1] + 1))
    np.testing.assert_array_equal(ids, membership["target"]["point_ids"])
    positions = np.searchsorted(prior["original_ids"], ids)
    np.testing.assert_array_equal(prior["original_ids"][positions], ids)
    x, q2, y = prior["kinematics"][positions].T
    index = np.flatnonzero(q2 == fixed["q2_slice"])
    np.testing.assert_array_equal(np.intersect1d(x[index], fixed["probe_x"]), fixed["probe_x"])
    scores, rows, links = {}, [], []
    exp = prior["covariance_exp"]
    center_delta = prior["future_predictions"][:, 0] - prior["past_predictions"][:, 0]
    scores["centre_rms"] = float(np.sqrt(np.mean(center_delta**2)))
    for role, array in results.items():
        predictions = prior[f"{role}_predictions"]
        np.testing.assert_array_equal(prior[f"{role}_member_ids"], array["member_ids"])
        np.testing.assert_array_equal(prior[f"{role}_central"], predictions[:, 0])
        member_errors = predictions[:, 1:]
        centered = member_errors - member_errors.mean(axis=1, keepdims=True)
        pdf_cov = centered @ centered.T / (member_errors.shape[1] - 1)
        residual = prior["data"] - predictions[:, 0]
        values = [quadratic(residual, exp), quadratic(residual, exp + pdf_cov)]
        target = published_checks["roles"][role]["chi2"]
        np.testing.assert_allclose(values, [target["experiment_member0"], target["total_member0"]],
                                   atol=1e-8, rtol=1e-8)
        errors = np.sqrt(np.diag(pdf_cov))
        scores[role] = {"chi2_exp_per_point": values[0] / len(ids),
                        "chi2_total_per_point": values[1] / len(ids),
                        "median_pdf_sigma": float(np.median(errors))}
        for j in index:
            rows.append({"fit": role, "point_id": ids[j], "x_Bj": x[j], "Q2_GeV2": q2[j],
                         "DIS_y": y[j], "data": prior["data"][j], "experimental_sigma": np.sqrt(exp[j, j]),
                         "member0": predictions[j, 0], "pdf_sigma": errors[j]})
            observable = member_errors[j]
            for mass in array["anchors_GeV"]:
                gg = array["luminosity"][np.searchsorted(array["mass_GeV"], mass), 1:]
                links.append({
                    "fit": role, "point_id": ids[j], "x_Bj": x[j], "Q2_GeV2": q2[j], "mass_GeV": mass,
                    "pearson": np.corrcoef(observable, gg)[0, 1],
                    "pearson_first50": np.corrcoef(observable[:50], gg[:50])[0, 1],
                    "pearson_last50": np.corrcoef(observable[50:], gg[50:])[0, 1],
                })
    return scores, rows, links


def rapidity_rows(cfg, arrays):
    rows, main, covariances = [], [], []
    for role, values in arrays.items():
        for j, mass in enumerate(values["anchors_GeV"]):
            i = np.searchsorted(values["mass_GeV"], mass)
            total = values["luminosity"][i]
            band = values["bands"][j]
            cov = np.cov(band[:, 1:], ddof=1)
            variance = np.var(total[1:], ddof=1)
            np.testing.assert_allclose(cov.sum(), variance, atol=0, rtol=2e-7)
            covariances.append(cov)
            for k, values_in_band in enumerate(band):
                y_lo, y_hi = values["band_edges"][j, k:k+2]
                rows.append({
                    "fit": role, "mass_GeV": mass, "band": k, "abs_y_min": y_lo, "abs_y_max": y_hi,
                    "smaller_x_min": mass / cfg["sqrts_GeV"] * np.exp(-y_hi),
                    "smaller_x_max": mass / cfg["sqrts_GeV"] * np.exp(-y_lo),
                    "larger_x_min": mass / cfg["sqrts_GeV"] * np.exp(y_lo),
                    "larger_x_max": mass / cfg["sqrts_GeV"] * np.exp(y_hi),
                    "centre_fraction": values_in_band[0] / total[0],
                    "central_luminosity": values_in_band[0], "sigma": np.sqrt(cov[k, k]),
                    "covariance_row_sum_over_full_variance": cov[k].sum() / variance,
                })
            mid = values["midrapidity_xg"][j]
            main.append({
                "fit": role, "mass_GeV": mass, "small_leg_x_threshold": cfg["low_leg_x_threshold"],
                "full_centre": total[0], "full_sigma": np.sqrt(variance),
                "sigma_if_rapidity_bins_uncorrelated": np.sqrt(np.trace(cov)),
                "off_diagonal_fraction_of_variance": (cov.sum() - np.trace(cov)) / variance,
                "y0_x": mass / cfg["sqrts_GeV"], "y0_xg_centre": mid[0],
                "y0_xg_sigma": np.std(mid[1:], ddof=1),
                "y0_product_sigma_over_centre_pct": 100 * np.std(mid[1:]**2, ddof=1) / mid[0]**2,
                "low_leg_centre_fraction": values["low_leg"][j, 0] / total[0],
                "central_window_centre": band[0, 0], "central_window_sigma": np.sqrt(cov[0, 0]),
            })
    return rows, main, covariances


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("study", "calculation", "prior", "output"):
        parser.add_argument(label, type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.study.read_text())
    arrays = {role: load_arrays(args.calculation / f"{role}.npz") for role in cfg["fits"]}
    a, b = [arrays[k] for k in ("past", "future")]
    for key in ("x", "q_GeV", "mass_GeV", "anchors_GeV", "member_ids"):
        np.testing.assert_array_equal(a[key], b[key])
    np.testing.assert_array_equal(a["member_ids"], np.arange(101))
    checks = {role: validate(cfg, values) for role, values in arrays.items()}
    pdf_rows = [dict(Q_GeV=q, x=x, **pair(a["xg"][i, j], b["xg"][i, j]))
                for i, q in enumerate(a["q_GeV"]) for j, x in enumerate(a["x"])]
    lum_rows = [dict(mass_GeV=m, **pair(a["luminosity"][i], b["luminosity"][i]))
                for i, m in enumerate(a["mass_GeV"])]
    report, hera, links = hera_rows(
        cfg, load_arrays(args.prior / "results/native/native.npz"), arrays,
        json.loads((args.prior / "results/checks.json").read_text()),
        json.loads((args.prior / "inputs/training-membership.json").read_text()))
    bands, variance, covariances = rapidity_rows(cfg, arrays)
    args.output.mkdir()
    for name, rows in (("gluon", pdf_rows), ("luminosity", lum_rows), ("hera_slice", hera),
                       ("hera_luminosity_correlations", links), ("rapidity_bands", bands),
                       ("luminosity_diagnostics", variance)):
        save_csv(args.output / f"{name}.csv", rows)
    np.savez_compressed(args.output / "rapidity_covariances.npz",
                        fit=list(arrays), mass_GeV=a["anchors_GeV"],
                        covariance=np.asarray(covariances).reshape(len(arrays), len(a["anchors_GeV"]), 3, 3))
    (args.output / "checks.json").write_text(json.dumps({
        "hera_points": 377, "hera": report, "numerical_checks": checks,
    }, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"hera": report, "numerical_checks": checks}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
