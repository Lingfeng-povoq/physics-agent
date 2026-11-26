"""Independently check the native report's exported arrays on the real LHAPDF inputs."""

import argparse
from html.parser import HTMLParser
from inspect import signature
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd
from ruamel.yaml import YAML
from scipy.integrate import quad, simpson
from validphys.core import PDF
from validphys.gridvalues import evaluate_luminosity
from validphys.pdfgrids import distance_grids, lumigrid1d, variance_distance_grids, xplotting_grid

from physics_agent.tools.lhapdf_derived import LHAPDFEnsemble
from physics_agent.tools.native_pdf_report import strange_fraction_grids
from physics_agent.tools.pdf_luminosity import Luminosity


class ReportLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = set()
        self.fragments = set()
        self.anchors = set()
        self.tables = 0
        self.images = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.tables += tag == "table"
        self.images += tag == "img"
        if "id" in attrs:
            self.anchors.add(attrs["id"])
        for attr in ("href", "src"):
            if attr in attrs:
                link = urlsplit(attrs[attr])
                if not link.scheme and not link.netloc:
                    if link.path:
                        self.paths.add(unquote(link.path))
                    elif link.fragment:
                        self.fragments.add(unquote(link.fragment))


def check_report(root):
    parser = ReportLinks()
    parser.feed((root / "index.html").read_text())
    references = set(parser.paths)
    for path in parser.paths:
        sheet = root / path
        if sheet.suffix == ".css" and sheet.is_file():
            for match in re.findall(r"url\(([^)]*)\)", sheet.read_text(encoding="utf-8")):
                parsed = urlsplit(match.strip().strip("\"'"))
                if parsed.path and not parsed.scheme and not parsed.netloc:
                    references.add(str(Path(path).parent / unquote(parsed.path)))
    broken = sorted(path for path in references if not (root / path).exists())
    broken_fragments = sorted(parser.fragments - parser.anchors)
    if broken or broken_fragments or not (parser.tables and parser.images):
        raise ValueError(f"Broken or empty report: {broken=}, {broken_fragments=}")
    return {"local_paths": sorted(references), "anchors": len(parser.fragments),
            "html_tables": parser.tables, "html_images": parser.images}


def read_table(root, name, index):
    return pd.read_csv(root / "tables" / f"{name}.csv", sep="\t", index_col=index)


def vector(values):
    return np.asarray(list(values.values()), dtype=float)


def independent_stats(values):
    replicas = values[1:]
    mean = replicas.sum(axis=0) / len(replicas)
    sigma = np.sqrt(((replicas - mean) ** 2).sum(axis=0) / len(replicas))
    # Native percentiles use linear interpolation at (Nrep - 1)*p.
    ordered = np.sort(replicas, axis=0)
    rank = (len(replicas) - 1) * np.array([0.1587, 0.8413])
    lower = rank.astype(int)
    fraction = (rank - lower).reshape((-1,) + (1,) * (values.ndim - 1))
    intervals = ordered[lower] + fraction * (ordered[lower + 1] - ordered[lower])
    return values[0], sigma, *intervals


def assert_close(a, b, tol, *, distance=False):
    prefix = "distance" if distance else "pdf"
    np.testing.assert_allclose(a, b, rtol=tol[f"{prefix}_rtol"], atol=tol[f"{prefix}_atol"],
                               equal_nan=True)


def check_summary(raw, summary, tol):
    member_values = raw.loc[summary.index].to_numpy().T
    expected = np.stack(independent_stats(member_values), axis=1)
    assert_close(summary.to_numpy(), expected, tol)
    return len(summary)


def grid_member_ids(table, size):
    if list(table.columns) != [f"member_{i}" for i in range(size)] or not table.index.is_unique:
        raise ValueError("Missing, reordered or duplicate PDF member/point identities")


def check_curves(report, card, spec, pdfs, ensembles, arrays):
    tol = spec["tolerances"]
    idx = ["pdf", "flavour", "x"]
    base = read_table(report, "pdf_members", idx)
    sea = read_table(report, "sea_pdf_members", idx)
    norm = read_table(report, "normalized_normalized_pdf_members", idx)
    distances = read_table(report, "normalized_pdf_distance_values", idx)
    summary_rows = sum(
        check_summary(raw, read_table(report, name, idx), tol)
        for raw, name in [(base, "pdf_summary"), (sea, "sea_pdf_summary")]
    )
    ref = card["normalized"]["normalize_to"]
    names = [pdf.name for pdf in pdfs]
    ref_index = ref - 1 if isinstance(ref, int) else names.index(ref)
    ref_name = names[ref_index]
    for pdf in pdfs:
        grid_member_ids(base.loc[pdf.name], pdf.get_members())
        grid_member_ids(sea.loc[pdf.name], pdf.get_members())
        grid_member_ids(norm.loc[pdf.name], pdf.get_members())
        assert_close(norm.loc[pdf.name], base.loc[pdf.name].div(base.loc[ref_name]["member_0"], axis=0), tol)
        for table in (base, sea):
            for flavour in table.loc[pdf.name].index.unique("flavour"):
                grid = table.loc[(pdf.name, flavour)]
                coefficients = {int(pid): weight for pid, weight in spec["curve_coefficients"][flavour].items()}
                sample = grid.iloc[spec["curve_indices"]]
                reference = np.array([
                    vector(ensembles[pdf.name].point(coefficients, x, card["Q"]).members.as_dict())
                    for x in sample.index
                ])
                assert_close(sample, reference, tol)
                arrays[f"{pdf.name}_{flavour}_curve_x"] = sample.index.to_numpy()
                arrays[f"{pdf.name}_{flavour}_curve_reference"] = reference

    grids = [xplotting_grid(pdf, card["Q"], ("log", base.loc[(pdf.name, card["flavours"][0])].index.values),
                            basis=card["basis"], flavours=card["flavours"]) for pdf in pdfs]
    direct = []
    for pdf, grid in zip(pdfs, grids, strict=True):
        values = base.loc[pdf.name].to_numpy().T.reshape(grid.grid_values.data.shape)
        assert_close(grid.grid_values.data, values, tol)
        direct.append(values)
    centres, sigmas, _, _ = zip(*(independent_stats(values) for values in direct), strict=True)
    counts = [pdf.get_members() for pdf in pdfs]  # native denominator includes member 0
    sampling_variances = [
        (np.mean((values[1:] - centre) ** 4, axis=0) - (n - 3) / (n - 1) * sigma**4) / n
        for values, centre, sigma, n in zip(direct, centres, sigmas, counts, strict=True)
    ]
    expected = np.stack([
        abs(centres[0] - centres[1]) / np.sqrt(sigmas[0]**2 / counts[0] + sigmas[1]**2 / counts[1]),
        abs(sigmas[0]**2 - sigmas[1]**2) / np.sqrt(sum(sampling_variances)),
    ], axis=-1)
    other = 1 - ref_index
    swapped_columns = []
    for col, provider in enumerate((distance_grids, variance_distance_grids)):
        same = provider(pdfs, grids, normalize_to=ref_index)[ref_index].grid_values.data
        reverse = provider(pdfs[::-1], grids[::-1], normalize_to=ref_index)
        swapped = reverse[other].grid_values.data.reshape(expected.shape[:-1])
        np.testing.assert_array_equal(same, 0)
        np.testing.assert_array_equal(reverse[ref_index].grid_values.data, 0)
        np.testing.assert_array_equal(distances.loc[ref_name].iloc[:, col], 0)
        assert_close(swapped, expected[..., col], tol, distance=True)
        swapped_columns.append(swapped)
    actual = distances.loc[names[other]].to_numpy().reshape(expected.shape)
    assert_close(actual, expected, tol, distance=True)
    arrays["distance_reference"] = expected
    arrays["distance_swapped"] = np.stack(swapped_columns, axis=-1)
    return {"summary_rows": summary_rows, "distance_points_per_kind": expected[..., 0].size,
            "distance_max_abs_difference": float(np.max(abs(expected - actual))),
            "normalization_reference": ref_name, "members_in_distance_denominator": counts}


def check_rs(report, card, spec, pdfs, ensembles, arrays):
    tol = spec["tolerances"]
    idx = ["pdf", "flavour", "x"]
    raw = read_table(report, "strangeness_strange_fraction_members", ["quantity", *idx])
    ratios, operands = raw.loc["ratio"], raw.loc["denominator_xf"]
    config = card["strangeness"]
    limits = {"denominator_atol": config["rs_denominator_atol"],
              "denominator_rtol": config["rs_denominator_rtol"]}
    rows = check_summary(ratios, read_table(report, "strangeness_strange_fraction_summary", idx), tol)
    diagnostics = {}
    for pdf in pdfs:
        name = pdf.name
        grid_member_ids(ratios.loc[name], pdf.get_members())
        grid_member_ids(operands.loc[name], pdf.get_members())
        points = ratios.loc[(name, "Rs")].index
        reference, denom, invalid = [], [], []
        for x in points:
            rec = ensembles[name].point_ratio(
                {3: 1, -3: 1}, {-2: 1, -1: 1}, x, card["Q"], **limits
            )
            d = vector(rec.denominator.members.as_dict())
            r = vector(rec.ratio.as_dict())
            # Keep the underlying diagnostic, including when an entire point is masked.
            bad = not rec.ratio.complete or np.any(d <= rec.ratio.denominator_threshold)
            invalid.append(bad)
            reference.append(np.full_like(r, np.nan) if bad else r)
            denom.append(d)
        reference, denom = np.array(reference), np.array(denom)
        assert_close(ratios.loc[name], reference, tol)
        assert_close(operands.loc[name], denom, tol)
        arrays[f"{name}_rs_reference"] = reference
        arrays[f"{name}_rs_denominator_xf"] = denom
        arrays[f"{name}_rs_x"] = points.to_numpy()
        diagnostics[name] = {
            "invalid_points": np.flatnonzero(invalid).tolist(),
            "minimum_denominator_xf": float(denom.min()),
            "max_abs_difference": float(np.nanmax(abs(ratios.loc[name].to_numpy() - reference))),
        }

    # Exercise an actual high-x input where the sign or magnitude guard matters.
    unsafe_grids, unsafe_den = strange_fraction_grids(pdfs, card["Q"], 0.7, 1, 25, 1e-8, 1e-3)
    for pdf, grid, den in zip(pdfs, unsafe_grids, unsafe_den, strict=True):
        limits = 1e-8 + 1e-3 * np.max(abs(den), axis=0)
        unsafe = np.any(den <= limits, axis=0)
        if not unsafe.any():
            raise ValueError(f"High-x negative-path fixture had no unsafe points for {pdf.name}")
        np.testing.assert_array_equal(np.isnan(grid.grid_values.data[:, 0, :]),
                                      np.broadcast_to(unsafe, den.shape))
        diagnostics[pdf.name]["high_x_masked_points"] = grid.xgrid[unsafe].tolist()
        arrays[f"{pdf.name}_rs_high_x"] = grid.xgrid
        arrays[f"{pdf.name}_rs_high_x_denominator"] = den
        arrays[f"{pdf.name}_rs_high_x_native"] = grid.grid_values.data[:, 0, :]
    return {"summary_rows": rows, "by_pdf": diagnostics}


def check_slope(report, card, spec, pdfs, ensembles, arrays):
    tol = spec["tolerances"]
    idx = ["pdf", "flavour", "x"]
    raw = read_table(report, "slope_pdf_members", idx)
    rows = check_summary(raw, read_table(report, "slope_pdf_summary", idx), tol)
    config = card["slope"]
    flavour, = config["flavours"]
    coeffs = {int(pid): weight for pid, weight in spec["curve_coefficients"][flavour].items()}
    indices = np.array(spec["derivative_indices"])
    ratios = {}
    for pdf in pdfs:
        name = pdf.name
        grid = raw.loc[(name, flavour)]
        grid_member_ids(grid, pdf.get_members())
        all_x = grid.index.to_numpy()
        x = all_x[indices]
        direct = []
        for h in spec["derivative_log_steps"]:
            values = []
            for point in x:
                hi = ensembles[name].point(coeffs, point * np.exp(h), card["Q"])
                lo = ensembles[name].point(coeffs, point * np.exp(-h), card["Q"])
                values.append((vector(hi.members.as_dict()) - vector(lo.members.as_dict())) / (2*h))
            direct.append(values)
        direct = np.asarray(direct)
        native = [grid.to_numpy()[indices]]
        for factor in (2, 4):
            dense_x = np.geomspace(config["xmin"], config["xmax"], factor * len(all_x), endpoint=False)
            np.testing.assert_allclose(dense_x[indices * factor], x, rtol=1e-13, atol=0)
            dense = xplotting_grid(pdf, card["Q"], ("log", dense_x), basis=card["basis"],
                                   flavours=[flavour], derivative=1)
            native.append(dense.grid_values.data[:, 0, indices * factor].T)
        native = np.asarray(native)
        scale = np.max(abs(direct[-1]))
        delta = np.max(abs(native - direct[-1]), axis=(1, 2)) / scale
        step_change = np.max(abs(np.diff(direct, axis=0)), axis=(1, 2)) / scale
        assert delta[0] <= tol["derivative_report_scaled_atol"], delta
        assert delta[-1] <= tol["derivative_fine_scaled_atol"] and delta[-1] < delta[0], delta
        assert step_change[-1] <= tol["derivative_step_scaled_atol"] and step_change[-1] < step_change[0], step_change
        arrays[f"{name}_derivative_x"] = x
        arrays[f"{name}_derivative_direct"] = direct
        arrays[f"{name}_derivative_native"] = native
        ratios[name] = {"absolute_scale": float(scale), "native_vs_direct": delta.tolist(),
                        "independent_step_changes": step_change.tolist()}
    return {"summary_rows": rows, "by_pdf": ratios}


def check_luminosity(report, card, spec, pdfs, ensembles, arrays):
    tol = spec["tolerances"]
    mass_cfg, surface_cfg = card["mass"], card["surface"]
    energy, cutoff = mass_cfg["sqrts"], mass_cfg["y_cut"]
    if ((surface_cfg["sqrts"], surface_cfg["y_lim"]) != (energy, cutoff)
            or mass_cfg["lumi_channel"] != "gg" or surface_cfg["lumi_channel"] != "gg"):
        raise ValueError("The independent luminosity verifier is for matched pp gg")
    idx = ["pdf", "mass_GeV"]
    raw1d = read_table(report, "mass_luminosity_members", idx)
    rows = check_summary(raw1d, read_table(report, "mass_luminosity_summary", idx), tol)
    # validphys 4.1.6 lumigrid1d overrides epsrel but leaves QUADPACK's epsabs.
    native_epsabs = signature(quad).parameters["epsabs"].default
    native_epsrel = 5e-4
    by_pdf = {}
    for path in sorted((report / "tables").glob("*_luminosity_surface_members.csv")):
        surface = read_table(report, path.stem, ["pdf", "mass_GeV", "y"])
        names = surface.index.unique("pdf")
        name, = names
        pdf = next(pdf for pdf in pdfs if pdf.name == name)
        ensemble = ensembles[name]
        grid_member_ids(surface, pdf.get_members())
        grid_member_ids(raw1d.loc[name], pdf.get_members())
        table = surface.loc[name]
        all_m = table.index.unique("mass_GeV").to_numpy()
        all_y = table.index.unique("y").to_numpy()
        np.testing.assert_array_equal(table.index.to_flat_index(),
                                      pd.MultiIndex.from_product([all_m, all_y]).to_flat_index())
        weights = table.to_numpy().reshape(len(all_m), len(all_y), pdf.get_members())
        physical_limit = -np.log(all_m / energy)
        np.testing.assert_array_equal(np.all(np.isfinite(weights), axis=-1), all_y < physical_limit[:, None])
        np.testing.assert_array_equal(np.all(np.isnan(weights), axis=-1), all_y >= physical_limit[:, None])
        native_set = pdf.load()
        cases = []
        for mass_i in spec["surface_mass_indices"]:
            mass = all_m[mass_i]
            assert mass_cfg["mxmin"] <= mass <= mass_cfg["mxmax"]
            definition = Luminosity(energy, mass, ((21, 21, 1),), y_min=-cutoff, y_max=cutoff)
            _, bound = definition.rapidity_bounds
            expected_1d = lumigrid1d(pdf, "gg", energy, y_cut=cutoff, nbins_m=1,
                                    mxmin=mass, mxmax=energy, scale="linear")
            assert expected_1d.m[0] == mass
            mass_curve = raw1d.loc[name]
            mass_n = int(np.argmin(abs(mass_curve.index - mass)))
            np.testing.assert_allclose(mass_curve.index[mass_n], mass, rtol=2e-14, atol=0)
            one = mass_curve.iloc[mass_n].to_numpy()
            np.testing.assert_allclose(one, expected_1d.grid_values.data[:, 0], rtol=2e-10, atol=2e-18)
            project = ensemble.luminosity(definition, backend="lhapdf", epsrel=1e-8)
            ref = vector(project.members.as_dict())
            denom = np.maximum(abs(ref), np.max(abs(ref)) * tol["luminosity_scale_floor"])
            def native_integrand(y, member):
                x1, x2 = definition.fractions(y)
                return evaluate_luminosity(native_set, member, energy**2, mass, x1, x2, "gg")

            precision = np.array([
                quad(native_integrand, -bound, bound, args=(member,),
                     epsabs=tol["native_kernel_quad_epsabs"],
                     epsrel=tol["native_kernel_quad_epsrel"], limit=150)[0]
                for member in range(pdf.get_members())
            ])
            precise_vs_project = float(np.max(abs(precision - ref) / denom))
            samples = []
            add_physical_edge = not cutoff < physical_limit[mass_i]
            for factor in spec["surface_resolution_factors"]:
                y = np.linspace(0, cutoff, (len(all_y) - 1) * factor + 1)
                y = np.append(y[y < bound], bound)
                if factor == 1:
                    if add_physical_edge:
                        plotted = weights[mass_i, all_y < bound]
                        positive = np.vstack([plotted, np.empty(pdf.get_members())])
                    else:
                        positive = weights[mass_i].copy()
                    assert len(y) == len(positive)
                else:
                    positive = np.empty((len(y), pdf.get_members()))
                negative_direct = np.empty_like(positive)
                positive_direct = np.empty_like(positive)
                for member in range(pdf.get_members()):
                    xf = ensemble.member_evaluator(member)
                    for i, rapidity in enumerate(y):
                        x1, x2 = definition.fractions(rapidity)
                        direct = xf(21, x1, mass) * xf(21, x2, mass) / mass**2
                        positive_direct[i, member] = direct
                        negative_direct[i, member] = xf(21, x2, mass) * xf(21, x1, mass) / mass**2
                        if factor != 1 or (i == len(y) - 1 and add_physical_edge):
                            positive[i, member] = evaluate_luminosity(
                                native_set, member, energy**2, mass, x1, x2, "gg"
                            )
                kernel_atol = 1e-13 * np.max(abs(positive_direct))
                np.testing.assert_allclose(positive, positive_direct, rtol=2e-12, atol=kernel_atol)
                np.testing.assert_array_equal(negative_direct, positive_direct)
                samples.append(2 * simpson(positive, x=y, axis=0))
                arrays[f"{name}_lumi_{mass_i}_y_{factor}"] = y
                arrays[f"{name}_lumi_{mass_i}_surface_{factor}"] = positive
            integrated = np.asarray(samples)
            error = np.max(abs(integrated - ref) / denom, axis=1)
            shift = np.max(abs(np.diff(integrated, axis=0)) / denom, axis=1)
            native_error = float(np.max(abs(one - ref) / denom))
            surface_vs_native = float(np.max(abs(integrated[-1] - one) / denom))
            strict_pass = max(native_error, surface_vs_native) <= tol["luminosity_rtol"]
            if mass_i in spec["strict_native_mass_indices"]:
                assert strict_pass, (name, mass, native_error, surface_vs_native)
            assert np.all(abs(one - ref) <= np.maximum(native_epsabs, native_epsrel * abs(ref)))
            assert error[-1] <= tol["luminosity_refined_rtol"], (name, mass, error)
            assert precise_vs_project <= tol["luminosity_refined_rtol"]
            assert np.max(abs(integrated[-1] - precision) / denom) <= tol["luminosity_refined_rtol"]
            assert shift[-1] <= tol["luminosity_refined_rtol"] and shift[-1] < shift[0], (name, mass, shift)
            arrays[f"{name}_lumi_{mass_i}_integrated"] = integrated
            arrays[f"{name}_lumi_{mass_i}_1d"] = one
            arrays[f"{name}_lumi_{mass_i}_1d_precise_native_kernel"] = precision
            arrays[f"{name}_lumi_{mass_i}_project"] = ref
            cases.append({"mass_GeV": mass, "y_max": bound, "integrated_by_resolution": integrated[:, 0].tolist(),
                          "native_1d_member_0": float(one[0]), "project_member_0": float(ref[0]),
                          "surface_vs_project": error.tolist(), "refinement_shifts": shift.tolist(),
                          "native_1d_vs_project": native_error,
                          "native_1d_vs_project_max_abs_GeV_minus2": float(np.max(abs(one - ref))),
                          "surface_vs_native_1d": surface_vs_native,
                          "strict_relative_pass": strict_pass,
                          "precise_native_kernel_vs_project": precise_vs_project,
                          "role": ("strict default native comparison"
                                   if mass_i in spec["strict_native_mass_indices"]
                                   else "phase-space boundary diagnostic")})
        by_pdf[name] = {"surface_shape_mass_y_member": list(weights.shape), "cases": cases}
    assert set(by_pdf) == {pdf.name for pdf in pdfs}
    return {"summary_rows": rows, "native_quad_epsabs_GeV_minus2": native_epsabs,
            "native_quad_epsrel": native_epsrel, "by_pdf": by_pdf}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--card", type=Path, default=Path(__file__).with_name("report.yml"))
    parser.add_argument("--spec", type=Path, default=Path(__file__).with_name("verification.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    card = YAML(typ="safe").load(args.card)
    spec = json.loads(args.spec.read_text())
    pdfs = [PDF(p["id"]) for p in card["pdfs"]]
    if len(pdfs) != 2 or len({pdf.name for pdf in pdfs}) != 2:
        raise ValueError("This example verifier expects two distinct replica PDF sets")
    ensembles = {pdf.name: LHAPDFEnsemble(pdf.name, positivity="native") for pdf in pdfs}
    for pdf in pdfs:
        assert pdf.error_type == "replicas"
        assert pdf.get_members() == ensembles[pdf.name].ensemble.size
    for key in ("mass", "surface"):
        cfg = card[key]
        lower = cfg.get("mxmin", 10)
        upper = cfg.get("mxmax", cfg["sqrts"])
        for ensemble in ensembles.values():
            for meta in ensemble.provenance["member_settings"]:
                assert meta["q_min"] <= min(lower, card["Q"])
                assert max(upper, card["Q"]) <= meta["q_max"]
                assert meta["grid_x_min"] <= (lower / cfg["sqrts"])**2
                assert meta["grid_x_max"] >= 1
    (args.output / "ensemble-inputs.json").write_text(json.dumps(
        {name: ensemble.provenance for name, ensemble in ensembles.items()}, indent=2
    ) + "\n")
    arrays = {}
    results = {"status": "passed", "report": check_report(args.report)}
    for label, check in (("curves", check_curves), ("rs", check_rs),
                         ("slope", check_slope), ("luminosity", check_luminosity)):
        results[label] = check(args.report, card, spec, pdfs, ensembles, arrays)
        print(f"{label}: passed", flush=True)
    np.savez_compressed(args.output / "reference-arrays.npz", **arrays)
    (args.output / "checks.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
