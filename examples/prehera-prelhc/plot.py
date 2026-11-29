"""Draw the study figures from the audited, member-derived CSV files."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, NullFormatter
import numpy as np
import pandas as pd


STYLES = {"past": ("PreHera", "#965128"), "future": ("PreLHC", "#176f91")}


def save(fig, output, name):
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"{name}.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def gluon_plot(table, energy, output):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.3), layout="constrained")
    for ax, (q, values) in zip(axes.ravel(), table.groupby("Q_GeV"), strict=True):
        for role, (label, color) in STYLES.items():
            center = values[f"{role}_member0"]
            sigma = values[f"{role}_sigma"]
            ax.plot(values.x, center, color=color, label=label)
            ax.fill_between(values.x, center - sigma, center + sigma, color=color, alpha=0.18)
        if q > 2:
            ax.axvline(q / energy, ls=":", color=".38", lw=1.0, label=r"$M/\sqrt{s}$ at $M=Q$")
        ax.set(xscale="log", yscale="symlog", xlabel=r"$x$", ylabel=r"$xg(x,Q)$", title=rf"$Q={q:g}$ GeV")
        lowest = min(0, *[(values[f"{role}_member0"] - values[f"{role}_sigma"]).min()
                          for role in STYLES])
        ax.set_ylim(bottom=lowest - 0.03)
        ax.grid(alpha=0.19)
    axes[0, 1].legend(frameon=False, fontsize=8)
    save(fig, output, "gluon")


def luminosity_plot(table, diagnostics, output):
    m = table.mass_GeV
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7, 7.2), layout="constrained")
    for role, (label, color) in STYLES.items():
        y = table[f"{role}_member0"]
        dy = table[f"{role}_sigma"]
        axes[0].plot(m, y, label=label, color=color)
        axes[0].fill_between(m, y - dy, y + dy, color=color, alpha=0.18, where=(y - dy > 0))
        axes[2].plot(m, table[f"{role}_relative_pct"], color=color, label=label)
        focus = diagnostics[diagnostics.fit == role]
        axes[2].scatter(focus.mass_GeV, 100 * focus.central_window_sigma / focus.central_window_centre,
                        marker="s", facecolors="none", edgecolors=color, s=27)
    axes[0].set(yscale="log", ylabel=r"$d\mathcal{L}_{gg}/dM^2$ [GeV$^{-2}$]")
    axes[0].legend(frameon=False)
    axes[1].axhline(1, color=".55", lw=0.8)
    axes[1].plot(m, table.centre_ratio, color="#29445a", label="Centre")
    axes[1].plot(m, table.sigma_ratio, color="#61824a", ls="--", label=r"Absolute PDF $\sigma$")
    axes[1].set(ylabel="PreLHC / PreHera")
    axes[1].legend(frameon=False, fontsize=9)
    axes[2].set(xlabel=r"$M$ [GeV]", ylabel=r"PDF $\sigma$/centre [%]")
    axes[2].text(0.02, 0.91, r"Lines: all $y$    Squares: $|y|<1$", transform=axes[2].transAxes, fontsize=8)
    for ax in axes:
        for mass in (125, 1000, 3000):
            ax.axvline(mass, ls=":", color=".65", lw=0.8, zorder=0)
        ax.set_xscale("log")
        ax.grid(alpha=0.15)
    axes[2].set_xticks([100, 125, 250, 500, 1000, 2000, 3500], labels=["100", "125", "250", "500", "1000", "2000", "3500"])
    axes[2].xaxis.set_minor_formatter(NullFormatter())
    save(fig, output, "gg-luminosity")


def hera_plot(table, links, cfg, output):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for role, (label, color) in STYLES.items():
        sub = table[table.fit == role].sort_values("x_Bj")
        axes[0].plot(sub.x_Bj, sub.member0, label=label, color=color)
        axes[0].fill_between(sub.x_Bj, sub.member0 - sub.pdf_sigma, sub.member0 + sub.pdf_sigma,
                             color=color, alpha=0.18)
        for mass, ls in [(125, "-"), (1000, "--"), (3000, ":")]:
            rows = links[(links.fit == role) & (links.mass_GeV == mass)].sort_values("x_Bj")
            axes[1].plot(rows.x_Bj, rows.pearson, color=color, ls=ls, label=f"{label} · {mass} GeV")
    axes[0].errorbar(sub.x_Bj, sub.data, yerr=sub.experimental_sigma, fmt="o", color="#222222",
                     ms=3, lw=0.8, label="H1 + ZEUS")
    axes[0].set(ylabel=r"$\sigma_{r,\rm NC}^{+}$",
                title=rf"$Q^2={cfg['hera']['q2_slice']:g}$ GeV$^2$")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set(ylabel=r"Replica Pearson $\rho$(DIS point, gg luminosity)", ylim=(-1.05, 1.05))
    axes[1].axhline(0, color=".6", lw=0.8)
    axes[1].legend(frameon=False, ncol=2, fontsize=7, loc="lower left")
    for ax in axes:
        ax.set(xscale="log", xlabel=r"$x_{\rm Bj}$")
        ax.grid(alpha=0.17)
    save(fig, output, "hera-luminosity")


def rapidity_plot(diag, output):
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8), layout="constrained")
    for role, (label, color) in STYLES.items():
        data = diag[diag.fit == role]
        axes[0].plot(data.mass_GeV, 100 * data.central_window_centre / data.full_centre, "o-",
                     color=color, label=label)
        axes[0].plot(data.mass_GeV, 100 * data.low_leg_centre_fraction, "s--", color=color)
        axes[1].plot(data.mass_GeV, 100 * data.off_diagonal_fraction_of_variance, "o-",
                     color=color, label=label)
    axes[0].set(ylabel="Share of central luminosity [%]")
    axes[0].legend(frameon=False, fontsize=8, loc="center right")
    axes[0].text(0.03, 0.85, r"Circles: $|y|<1$" "\n" r"Squares: $\min(x_1,x_2)<0.002$",
                 transform=axes[0].transAxes, fontsize=8)
    axes[1].axhline(0, color=".6", lw=0.8)
    axes[1].set(ylabel="Cross-bin covariance share of full variance [%]")
    for ax in axes:
        ax.set(xscale="log", xlabel=r"$M$ [GeV]")
        ax.set_xticks([125, 250, 500, 1000, 2000, 3000])
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(alpha=0.17)
    save(fig, output, "rapidity-covariance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "tables", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.study.read_text())
    args.output.mkdir()
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "lines.linewidth": 1.55, "pdf.fonttype": 42})
    def table(name):
        return pd.read_csv(args.tables / f"{name}.csv")

    gluon_plot(table("gluon"), cfg["sqrts_GeV"], args.output)
    diagnostics = table("luminosity_diagnostics")
    luminosity_plot(table("luminosity"), diagnostics, args.output)
    hera_plot(table("hera_slice"), table("hera_luminosity_correlations"), cfg, args.output)
    rapidity_plot(diagnostics, args.output)


if __name__ == "__main__":
    main()
