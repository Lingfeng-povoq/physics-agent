"""Render the Future Test with the native validphys/reportengine HTML application."""

from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd
from reportengine.figure import figure
from reportengine.table import table
from validphys.app import App, providers


def future_summary():
    return json.loads(Path("results/checks.json").read_text())


def future_arrays():
    with np.load("results/native/native.npz") as loaded:
        return dict(loaded)


@table
def future_scores(future_summary, future_arrays):
    rows = []
    points = future_summary["points"]
    for role, spec in future_summary["roles"].items():
        for name in ("member0", "replica_mean"):
            chi2 = spec["chi2"]
            if name == "member0":
                exp, tot = future_arrays[f"{role}_chi2_native"]
            else:
                exp, tot = chi2[f"experiment_{name}"], chi2[f"total_{name}"]
            rows.append({
                "Fit": spec["fit"], "HERA participation": spec["participation"], "Centre": name, "Points": points,
                "Experimental χ²": exp, "Total χ²": tot, "Experimental χ² per point": exp / points,
                "Total χ² per point": tot / points,
            })
    return pd.DataFrame(rows)


@table
def future_spectra(future_summary):
    rows = [("Shared experimental", future_summary["covariance_experimental"])]
    for role, values in future_summary["roles"].items():
        rows.extend(((f"{role} PDF", values["covariance_pdf"]),
                     (f"{role} total", values["covariance_total"])))
    return pd.DataFrame([{"Matrix": name, **stats} for name, stats in rows])


@table
def future_finite_members(future_summary):
    return pd.DataFrame([{"Fit": entry["fit"], **sample}
                         for entry in future_summary["roles"].values() for sample in entry["finite_members"]])


@figure
def future_coverage_plot(future_arrays):
    ids = future_arrays["point_ids"]
    x, q2 = future_arrays["kinematics"][:, :2].T
    excluded = np.setdiff1d(future_arrays["original_ids"], ids, assume_unique=True)
    fig, ax = plt.subplots(figsize=(6.9, 4.5), layout="constrained")
    ax.scatter(x[excluded], q2[excluded], s=18, facecolors="none", edgecolors="#a16936",
               linewidths=.75, label=f"Outside PreLHC archived cuts ({len(excluded)})")
    ax.scatter(x[ids], q2[ids], s=13, color="#275d88", alpha=.9, label=f"Common evaluation ({len(ids)})")
    ax.set(xscale="log", yscale="log", xlabel=r"$x_{\rm Bj}$", ylabel=r"$Q^2$ [GeV$^2$]")
    ax.grid(alpha=.18, which="major")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    return fig


@figure
def future_predictions_plot(future_arrays):
    ids = future_arrays["point_ids"]
    x, q2 = future_arrays["kinematics"][ids, :2].T
    exp = np.sqrt(np.diag(future_arrays["covariance_exp"]))
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.7), layout="constrained")
    for ax, slice_q2 in zip(axes.ravel(), (3.5, 12, 90, 1000), strict=True):
        idx = np.flatnonzero(q2 == slice_q2)
        if len(idx) == 0:
            raise ValueError(f"No retained points at Q2={slice_q2}")
        idx = idx[np.argsort(x[idx])]
        for key, name, color in (("past", "PreHera", "#9b522e"), ("future", "PreLHC", "#256887")):
            centre = future_arrays[f"{key}_central"][idx]
            sigma = np.sqrt(np.diag(future_arrays[f"{key}_covariance_pdf"])[idx])
            ax.fill_between(x[idx], centre - sigma, centre + sigma, color=color, alpha=.2, linewidth=0)
            ax.plot(x[idx], centre, color=color, lw=1.3, label=name)
        ax.errorbar(x[idx], future_arrays["data"][idx], yerr=exp[idx], fmt="o", color="#1e2128",
                    ms=2.5, lw=.7, label="H1 + ZEUS")
        ax.set(xscale="log", xlabel=r"$x_{\rm Bj}$", ylabel=r"$\sigma^+_{r,\rm NC}$",
               title=rf"$Q^2={slice_q2:g}$ GeV$^2$")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(alpha=.18)
    axes[0, 0].legend(loc="best", frameon=False, fontsize=8)
    return fig


if __name__ == "__main__":
    App(providers=[*providers, sys.modules[__name__]]).main()
