"""Thin adapters to released NNPDF/validphys and LHAPDF code.

The first version deliberately supports Monte Carlo PDF ensembles only.
It does not implement a new fit, PDF interpolator, covariance prescription,
or uncertainty estimator.
"""

import csv
from functools import cache
import importlib.metadata as metadata
from pathlib import Path

from physics_agent.state.records import files_record, write_json


@cache
def local_api():
    # Use the official API constructor with its documented local-only loader.
    # Acquisition belongs to the separate, bounded prepare command.
    from reportengine.api import API
    from validphys.app import providers
    from validphys.config import Config, Environment

    return API(providers, Config, Environment, net=False)


def local_loader(profile=None):
    """Return the official local-only loader, using the specified NNPDF profile."""
    from validphys.loader import Loader

    return Loader(profile)


def check_versions(pins):
    import lhapdf

    actual = {"nnpdf": metadata.version("nnpdf"), "lhapdf": lhapdf.version()}
    if actual != pins:
        raise ValueError(f"Version mismatch: requested {pins}, found {actual}. Change the task explicitly if intended.")
    lhapdf.setVerbosity(0)
    return actual


def pdf_record(pdf):
    if pdf.error_type != "replicas" or len(pdf) < 3:
        raise ValueError("This pilot requires a Monte Carlo ensemble with a central member and at least two replicas")
    directory = pdf.infopath.parent
    paths = [pdf.infopath] + [directory / f"{pdf.name}_{i:04d}.dat" for i in range(len(pdf))]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing PDF members: {missing[:3]}")
    return {
        "name": pdf.name,
        "metadata": pdf.info,
        "members": list(range(len(pdf))),
        "files": files_record(paths, directory),
        "central_value": "member 0; not recomputed from the compressed replica sample",
        "uncertainty": "validphys MCStats.std_error: population standard deviation of members 1..N (ddof=0)",
        "quantile_band": "validphys MCStats.errorbar68: percentiles 15.87 and 84.13",
    }


def write_rows(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def dataset_arguments(inputs):
    args = {key: value for key, value in inputs.items() if key != "pdfs"}
    args["pdf"] = inputs["pdfs"][0]
    if inputs["use_cuts"] == "nocuts":
        # Modern validphys requires an explicit mask. A single always-true
        # rule replaces all default rules and preserves the original all-bin
        # selection. An empty rules list would fall back to default rules.
        args["use_cuts"] = "internal"
        args["filter_rules"] = [{"dataset": inputs["dataset_input"]["dataset"], "rule": "True",
                                "reason": "Explicit all-point mask for the requested nocuts policy"}]
    return args


def require_close(actual, expected, tolerances, label):
    import numpy as np

    actual, expected = np.asarray(actual), np.asarray(expected)
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(expected)):
        raise ValueError(f"Non-finite numerical result: {label}")
    if not np.allclose(actual, expected, rtol=tolerances["native_rtol"], atol=tolerances["native_atol"]):
        raise ValueError(f"Numerical cross-check failed: {label}")
    return {"name": label, "passed": True, "max_absolute_difference": float(np.max(np.abs(actual - expected)))}


def pdf_compare(task, output):
    import lhapdf
    import matplotlib.pyplot as plt
    import numpy as np
    from validphys.pdfgrids import xplotting_grid

    API = local_api()
    inp = task["inputs"]
    x = np.geomspace(inp["x"]["min"], inp["x"]["max"], inp["x"]["points"])
    # Include human-readable checkpoints exactly, rather than interpolate the output table.
    checkpoints = [v for v in [0.001, 0.01, 0.1] if x.min() <= v <= x.max()]
    x = np.unique(np.concatenate([x, checkpoints]))
    q, flavours = inp["Q_GeV"], inp["flavours"]
    grids, provenance, checks, rows = [], [], [], []
    for name in inp["pdfs"]:
        pdf = API.pdf(pdf=name)
        provenance.append(pdf_record(pdf))
        info = pdf.info
        if not (info["XMin"] <= x.min() and x.max() <= info["XMax"] and info["QMin"] <= q <= info["QMax"]):
            raise ValueError(f"Requested grid exceeds the declared PDF range: {name}")
        if any(pid not in info["Flavors"] for pid in flavours):
            raise ValueError(f"Requested flavour absent from {name}")
        grid = xplotting_grid(pdf, q, xgrid=x, basis="flavour", flavours=flavours).grid_values
        if not np.isfinite(grid.data).all():
            raise ValueError(f"Non-finite PDF values for {name}")
        central, sigma = grid.central_value(), grid.std_error()
        lower, upper = grid.errorbar68()
        probes = np.unique(np.linspace(0, len(x)-1, 7, dtype=int))
        for member in [0, 1, len(pdf)-1]:
            direct_pdf = lhapdf.mkPDF(name, member)
            direct = np.array([[direct_pdf.xfxQ(pid, float(v), q) for v in x[probes]] for pid in flavours])
            checks.append(require_close(grid.data[member][:, probes], direct, task["validation"], f"{name}: member {member}, direct xfxQ vs validphys"))
        for j, pid in enumerate(flavours):
            for k, value in enumerate(x):
                rows.append({"pdf": name, "pid": pid, "x": float(value), "Q_GeV": q,
                             "xf_member0": float(central[j,k]), "xf_std_ddof0": float(sigma[j,k]),
                             "xf_q15_87": float(lower[j,k]), "xf_q84_13": float(upper[j,k]),
                             "relative_std": float(sigma[j,k]/abs(central[j,k])) if central[j,k] != 0 else ""})
        grids.append((central, sigma, lower, upper))
    write_rows(output / "pdf_values.csv", rows)
    write_json(output / "pdf_inputs.json", provenance)
    names = {21: "g", 2: "u", -2: "ubar", 1: "d", -1: "dbar", 3: "s", -3: "sbar", 4: "c", -4: "cbar", 5: "b", -5: "bbar"}
    for mode in ["ratio", "uncertainty"]:
        fig, axes = plt.subplots((len(flavours)+1)//2, 2, figsize=(11, 3*((len(flavours)+1)//2)), squeeze=False)
        for j, pid in enumerate(flavours):
            ax = axes.flat[j]
            denominator = grids[0][0][j]
            for name, (central, sigma, lower, upper) in zip(inp["pdfs"], grids):
                valid = np.abs(denominator if mode == "ratio" else central[j]) > 1e-14
                if mode == "ratio":
                    line, = ax.plot(x[valid], central[j,valid]/denominator[valid], label=name)
                    lo, hi = lower[j,valid]/denominator[valid], upper[j,valid]/denominator[valid]
                    ax.fill_between(x[valid], np.minimum(lo,hi), np.maximum(lo,hi), color=line.get_color(), alpha=.18)
                    ax.plot(x[valid], (central[j,valid]-sigma[j,valid])/denominator[valid], "--", color=line.get_color(), lw=.7)
                    ax.plot(x[valid], (central[j,valid]+sigma[j,valid])/denominator[valid], "--", color=line.get_color(), lw=.7)
                else:
                    ax.plot(x[valid], 100*sigma[j,valid]/np.abs(central[j,valid]), label=name)
            ax.set(xscale="log", xlabel="x", title=names[pid], ylabel="Ratio to first PDF" if mode == "ratio" else "Relative PDF uncertainty [%]")
            if mode == "uncertainty":
                ax.set_ylim(0, min(50, ax.get_ylim()[1]))
            else:
                ax.set_ylim(.5, 1.5)
                ax.axhline(1, color="0.6", lw=.6)
            ax.grid(alpha=.18)
        for ax in list(axes.flat)[len(flavours):]:
            ax.set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", fontsize=9)
        fig.suptitle(f"Released PDF comparison at Q = {q:g} GeV", fontsize=13)
        fig.tight_layout(rect=(0,.035,1,.97))
        fig.savefig(output / f"pdf_{mode}.png", dpi=170)
        fig.savefig(output / f"pdf_{mode}.svg")
        plt.close(fig)
    return {"metrics": {"pdf_sets": len(grids), "x_points": len(x), "flavours": len(flavours)},
            "numerical_checks": checks,
            "conventions": {"quantity": "x*f(x,Q)", "Q_unit": "GeV", "basis": "PDG flavour IDs", "reference": inp["pdfs"][0],
                            "uncertainty": "validphys MCStats; ddof=0, central=member0, percentiles=15.87/84.13"},
            "limitations": ["Uses published PDF grids; no refitting was performed.",
                            "The 100-replica compressed public ensembles do not establish pointwise equality with the original paper's plotting ensembles.",
                            "No digitized numerical reference for Figures 5.2/5.3 is supplied; paper agreement is not automatically certified.",
                            "PNG/SVG panels use fixed display limits; the CSV contains all computed values."]}


def dataset_chi2(task, output):
    import matplotlib.pyplot as plt
    import numpy as np
    import nnpdf_data
    from validphys.results import abs_chi2_data, chi2_stats

    API = local_api()
    inp = task["inputs"]
    args = dataset_arguments(inp)
    pdf = API.pdf(pdf=args["pdf"])
    write_json(output / "pdf_inputs.json", [pdf_record(pdf)])
    dataset = API.dataset(**args)
    mask = np.asarray(dataset.cuts.load(), dtype=int)
    if inp["use_cuts"] == "nocuts" and not np.array_equal(mask, np.arange(dataset.commondata.ndata)):
        raise ValueError("The explicit no-cuts adapter did not preserve every data point")
    write_json(output / "cut_mask.json", {"requested_policy": inp["use_cuts"], "native_arguments": args,
                                         "retained_indices": mask.tolist(), "original_points": dataset.commondata.ndata})
    data, theory = API.results(**args)
    native = abs_chi2_data((data, theory))
    metrics = {k: float(v) for k, v in chi2_stats(native).items()}
    metrics["npoints"] = int(metrics["npoints"])
    covariance = np.asarray(data.covmat)
    # Independent evaluation of the quadratic form, using an eigendecomposition
    # rather than the upstream Cholesky routine.
    eigenvalues, vectors = np.linalg.eigh(covariance)
    if np.min(eigenvalues) <= 0:
        raise ValueError("Experimental covariance is not positive definite")
    delta = np.asarray(theory.central_value) - np.asarray(data.central_value)
    independent = float(np.sum((vectors.T @ delta)**2 / eigenvalues))
    checks = [require_close(independent, metrics["central_mean"], task["validation"], "independent covariance quadratic form vs validphys")]
    replicas = np.asarray(theory.error_members)
    residuals = replicas - np.asarray(data.central_value)[:,None]
    independent_replicas = np.sum((vectors.T @ residuals)**2/eigenvalues[:,None], axis=0)
    native_replicas = native.replica_result.error_members().ravel()
    checks.append(require_close(independent_replicas, native_replicas, task["validation"], "all replica chi2 values vs independent covariance calculation"))
    if not np.isfinite(covariance).all() or not np.isfinite(replicas).all():
        raise ValueError("Non-finite predictions/covariance")
    write_rows(output / "chi2_summary.csv", [metrics])
    write_rows(output / "chi2_replicas.csv", [{"member": i+1, "chi2": float(v)} for i,v in enumerate(native_replicas)])
    write_rows(output / "data_theory.csv", [{"point_index": i, "data": float(d), "theory_member0": float(t),
                                           "experimental_total_sigma": float(s), "pdf_sigma_ddof0": float(p)}
                                          for i,(d,t,s,p) in enumerate(zip(data.central_value, theory.central_value, data.std_error, theory.std_error))])
    np.save(output / "experimental_covariance.npy", covariance)
    np.save(output / "theory_replica_predictions.npy", replicas)
    fig, ax = plt.subplots(figsize=(9,5.5))
    ax.hist(native_replicas, bins=10, color="#3f9d87", alpha=.85, edgecolor="white")
    ax.axvline(metrics["central_mean"], color="#203951", ls="--", label=f"Central chi2 = {metrics['central_mean']:.6f}")
    ax.set(xlabel=r"$\chi^2$", ylabel="PDF replicas", title=f"{inp['dataset_input']['dataset']} | {args['pdf']}")
    ax.legend()
    ax.text(.98,.95,f"Ndata = {metrics['npoints']}\nchi2 / Ndata = {metrics['chi2_per_data']:.6f}\nReplica mean = {metrics['perreplica_mean']:.6f}\nReplica std = {metrics['perreplica_std']:.6f}",transform=ax.transAxes,ha="right",va="top",fontsize=10)
    fig.tight_layout()
    fig.savefig(output / "chi2_distribution.png", dpi=180)
    fig.savefig(output / "chi2_distribution.svg")
    plt.close(fig)
    source = Path(nnpdf_data.__file__).parent
    card = source / "theory_cards" / f"{inp['theoryid']}.yaml"
    write_json(output / "theory_settings.json", dataset.thspec.get_description())
    # Hash the complete relevant commondata family, including variant metadata.
    family = inp["dataset_input"]["dataset"].rsplit("_", 1)[0]
    directory = source / "commondata" / family
    if not directory.is_dir():
        raise ValueError(f"Cannot locate dataset provenance directory: {directory}")
    write_json(output / "dataset_inputs.json", {"request": args, "files": files_record([card, *directory.rglob("*.yaml")], source)})
    return {"metrics": metrics, "numerical_checks": checks,
            "conventions": {"covariance": "experimental, use_t0=false; no PDF or theory covariance added", "central_prediction": "prediction from PDF member 0, not replica-averaged hadronic prediction", "replica_std": "population standard deviation (ddof=0)", "cuts": inp["use_cuts"], "covariance_condition_number": float(eigenvalues[-1]/eigenvalues[0])},
            "limitations": ["This reproduces a specified data-theory analysis using published PDFs; it does not refit the PDFs.",
                            "Agreement is assessed only against the explicitly listed published rounded numbers.",
                            "A good chi2 for one dataset does not validate a global PDF fit or establish an independent physics discovery."]}
