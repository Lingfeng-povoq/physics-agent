"""Member-resolved gluons and gg luminosities on two pinned historical releases."""

import argparse
from hashlib import sha256
import json
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import lhapdf
import numpy as np

from physics_agent.tools.lhapdf_derived import LHAPDFEnsemble
from physics_agent.tools.pdf_luminosity import Luminosity


def scan(spec, probes):
    lower, upper, count = spec
    return np.unique(np.r_[np.geomspace(lower, upper, count), probes])


def stage_central_header(fit, source_dir, destination):
    """Present the historical ID 0 to the project's strict central-member reader."""
    name = fit["fit"]
    source = (source_dir / name).resolve(strict=True)
    target = destination / name
    target.mkdir()
    central = source / f"{name}_0000.dat"
    raw = central.read_bytes()
    raw_sha = sha256(raw).hexdigest()
    if raw_sha != fit["pdf_grids"][0]["sha256"]:
        raise ValueError(f"Historical member 0 changed: {central}")
    header, body = raw.split(b"\n", 1)
    if header != b"PdfType: replica":
        raise ValueError(f"Unknown historical member-0 header: {central}")
    normalized = b"PdfType: central\n" + body
    (target / central.name).write_bytes(normalized)
    for file in [source / f"{name}.info", *(source / f"{name}_{i:04d}.dat" for i in range(1, 101))]:
        (target / file.name).symlink_to(file)
    return {"original_path": str(central), "original_sha256": raw_sha,
            "staged_sha256": sha256(normalized).hexdigest(),
            "unchanged_after_first_line_sha256": sha256(body).hexdigest(),
            "transformation": "PdfType: replica -> central for LHAPDF ID 0 only"}


def check_grid(pdf, fit, header):
    provenance = pdf.provenance
    metadata = provenance["set_metadata"]
    if (pdf.ensemble.error_type != "replicas" or pdf.ensemble.size != 101
            or int(metadata["OrderQCD"]) != 2 or float(metadata["AlphaS_MZ"]) != 0.1180024
            or metadata["FlavorScheme"] != "variable"):
        raise ValueError(f"Unexpected PDF metadata for {fit['fit']}")
    grid_zero, *other_members = provenance["member_files"].values()
    if grid_zero["sha256"] != header["staged_sha256"]:
        raise ValueError("LHAPDF did not resolve the isolated central member")
    for actual, expected in zip([provenance["set_file"], *other_members],
                                [fit["pdf_info"], *fit["pdf_grids"][1:]], strict=True):
        if actual["sha256"] != expected["sha256"] or actual["bytes"] != expected["bytes"]:
            raise ValueError(f"Historical member file identity mismatch: {actual['path']}")
    return provenance


def compute_luminosity(pdf, cfg, mass, low=None, high=None, backend="validphys"):
    definition = Luminosity(cfg["sqrts_GeV"], mass, ((21, 21, 1),), y_min=low, y_max=high)
    result = pdf.luminosity(definition, normalization="dL_dM2", backend=backend, **cfg["quadrature"])
    errors = [item["normalized_absolute_error_estimate"] for item in result.convergence]
    return np.asarray(result.members.values), np.asarray(errors), result.definition


def gg_reference(pdf, cfg, mass, panels):
    # Independent quadrature in log(x1), with x2=tau/x1 and Jacobian 1/M**2.
    energy = cfg["sqrts_GeV"]
    tau = (mass / energy) ** 2
    edges = np.linspace(np.log(tau), 0, panels + 1)
    nodes, weights = np.polynomial.legendre.leggauss(cfg["validation"]["gauss_order"])
    half_width = np.diff(edges)[:, None] / 2
    x1 = np.exp(((edges[:-1] + edges[1:])[:, None] / 2 + half_width * nodes).ravel())
    x2 = tau / x1
    measures = (half_width * weights).ravel() / mass**2
    values = []
    for member in range(pdf.ensemble.size):
        evaluate = pdf.member_evaluator(member)
        integrand = np.fromiter((evaluate(21, a, mass) * evaluate(21, b, mass)
                                 for a, b in zip(x1, x2, strict=True)), dtype=float, count=len(x1))
        values.append(float(measures @ integrand))
    return values


def calculate(cfg, membership, key, output, short, header, raw_probes):
    start = monotonic()
    name = cfg["fits"][key]
    fit = membership["fits"][key]
    if fit["fit"] != name:
        raise ValueError(f"Fit name differs from the held-out study: {name}")
    pdf = LHAPDFEnsemble(name, positivity=cfg["positivity"], data_version=cfg["data_version"])
    identity = check_grid(pdf, fit, header)
    observed = [pdf.member_evaluator(0)(21, x, q) for x, q, _ in raw_probes]
    np.testing.assert_array_equal(observed, [v for _, _, v in raw_probes])
    x = scan(cfg["x_scan"], cfg["x_probes"]) if not short else np.asarray(cfg["x_probes"])
    q = np.asarray(cfg["pdf_q_GeV"])
    anchors = np.asarray(cfg["mass_probes_GeV"] if not short else cfg["validation"]["independent_mass_GeV"])
    masses = scan(cfg["mass_scan_GeV"], anchors) if not short else anchors
    gluon = np.asarray([[pdf.point({21: 1}, xx, scale).members.values for xx in x] for scale in q])
    points_done = monotonic()
    print(f"{name}: PDF inputs and xg done in {points_done-start:.2f} s", flush=True)

    luminosity, quad_errors = [], []
    definitions = []
    for mass in masses:
        value, error, route = compute_luminosity(pdf, cfg, mass)
        luminosity.append(value)
        quad_errors.append(error)
        definitions.append(route)
    luminosity_done = monotonic()
    print(f"{name}: {len(masses)} complete gg mass nodes in {luminosity_done-points_done:.2f} s", flush=True)

    bands, band_edges, low_leg, midrapidity = [], [], [], []
    for mass in anchors:
        energy = cfg["sqrts_GeV"]
        ymax = np.log(energy / mass)
        edges = np.r_[np.minimum(cfg["abs_y_edges"], ymax), ymax]
        partition = []
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            if b > a:
                # pp gg is even in y for each member.
                piece, _, _ = compute_luminosity(pdf, cfg, mass, a, b, backend="lhapdf")
                partition.append(2 * piece)
            else:
                partition.append(np.zeros(pdf.ensemble.size))
        bands.append(partition)
        band_edges.append(edges)
        x0 = mass / energy
        y_low = max(0, np.log(x0 / cfg["low_leg_x_threshold"]))
        if y_low < ymax:
            piece, _, _ = compute_luminosity(pdf, cfg, mass, y_low, ymax, backend="lhapdf")
            low_leg.append(2 * piece)
        else:
            low_leg.append(np.zeros(pdf.ensemble.size))
        midrapidity.append(pdf.point({21: 1}, x0, mass).members.values)
    partitions_done = monotonic()

    check_m = np.asarray(cfg["validation"]["independent_mass_GeV"])
    panels = cfg["validation"]["log_x_panels"]
    reference = [gg_reference(pdf, cfg, mass, panels) for mass in check_m]
    refined = [gg_reference(pdf, cfg, mass, 2 * panels) for mass in check_m]
    np.savez_compressed(output / f"{key}.npz", x=x, q_GeV=q, xg=gluon, mass_GeV=masses,
                        luminosity=luminosity, quad_errors=quad_errors, anchors_GeV=anchors,
                        band_edges=band_edges, bands=bands, low_leg=low_leg, midrapidity_xg=midrapidity,
                        reference_mass_GeV=check_m, reference=reference, refined=refined,
                        member_ids=np.arange(pdf.ensemble.size))
    (output / f"{key}-identity.json").write_text(json.dumps({
        "fit": name, "input": identity, "member_0_header": header,
        "original_member_0_xg_probes": raw_probes, "luminosity": definitions,
        "nnpdf": version("nnpdf"), "numpy": np.__version__, "scipy": version("scipy"),
        "seconds": {"assets_and_pdf_points": points_done - start,
                    "lumi_mass_scan": luminosity_done - points_done,
                    "lumi_partitions": partitions_done - luminosity_done,
                    "reference_quadrature_and_save": monotonic() - partitions_done},
    }, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("study", "membership", "pdf_dir", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--short", action="store_true")
    args = parser.parse_args()
    cfg, membership = [json.loads(path.read_text()) for path in (args.study, args.membership)]
    lhapdf.setVerbosity(0)
    args.output.mkdir()
    local = args.output.resolve() / "lhapdf"
    local.mkdir()
    lhapdf.pathsPrepend(str(args.pdf_dir.resolve(strict=True)))
    headers, probes = {}, {}
    for key, name in cfg["fits"].items():
        fit = membership["fits"][key]
        if fit["fit"] != name:
            raise ValueError(f"Fit name differs from the held-out study: {name}")
        headers[key] = stage_central_header(fit, args.pdf_dir, local)
        original = lhapdf.mkPDF(name, 0)
        probes[key] = [[x, q, original.xfxQ(21, x, q)]
                       for q in cfg["pdf_q_GeV"] for x in cfg["x_probes"]]
    lhapdf.pathsPrepend(str(local))
    for key in cfg["fits"]:
        calculate(cfg, membership, key, args.output, args.short, headers[key], probes[key])


if __name__ == "__main__":
    main()
