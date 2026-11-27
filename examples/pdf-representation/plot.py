"""Plot the measured truncation and finite-sample spread from verification files."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    data = {
        name: json.loads((args.evidence/f"{name}-verified/checks.json").read_text())
        for name in ("compressed", "paired", "symmetric")
    }
    with np.load(args.evidence/"compressed-verified/arrays.npz") as stored:
        singular = stored["training_singular"]
    loss = np.array([np.sum(singular[k:]**2) / np.sum(singular**2) for k in range(len(singular))])
    kept = data["compressed"]["retained_directions"]
    pdf_axes = [f"P{i}" for i, _ in enumerate(data["compressed"]["validation"]["pdf_points"], 1)]
    fk_axes = [str(i) for i in data["compressed"]["validation"]["fk"]["point_ids"]]
    labels = pdf_axes + [rf"$F_2[{i}]$" for i in fk_axes]
    x = np.arange(len(labels))

    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelpad": 4, "svg.fonttype": "none"}):
        fig = plt.figure(figsize=(9.2, 6.4), layout="constrained")
        grid = fig.add_gridspec(2, 2, height_ratios=(1.02, 1.0))
        spectrum = fig.add_subplot(grid[0, 0])
        truncated = fig.add_subplot(grid[0, 1])
        sampling = fig.add_subplot(grid[1, :])

        spectrum.semilogy(np.arange(1, len(loss)), loss[1:], color="#206087")
        spectrum.scatter([kept], [loss[kept]], color="#a13c19", zorder=3)
        spectrum.annotate(f"{kept} directions\n{loss[kept]*100:.4f}% omitted", xy=(kept, loss[kept]),
                          xytext=(37, 0.0012), arrowprops={"arrowstyle": "-", "color": "#555"})
        spectrum.set(xlabel="Retained directions", ylabel="Omitted training variance", xlim=(0, 100))
        spectrum.set_title("MC → Hessian training grid", loc="left", fontsize=11)

        err = data["compressed"]["published_error_over_mc_replica_std"]
        truncated.scatter(x[:len(pdf_axes)], err[:len(pdf_axes)], color="#206087", label="PDF point")
        truncated.scatter(x[len(pdf_axes):], err[len(pdf_axes):], color="#a13c19", label="DIS FK")
        truncated.set(ylim=(0.38, 1.08), xlabel="PDF axis or SLAC point",
                      ylabel=r"$\sigma_{\mathrm{Hess}}/\sigma_{\mathrm{MC}}$", xticks=x, xticklabels=labels)
        truncated.set_title("Uncertainty after 16-direction compression", loc="left", fontsize=11)
        plt.setp(truncated.get_xticklabels(), rotation=34, ha="right")

        colours = {"paired": "#206087", "symmetric": "#a13c19"}
        tex = {"paired": "MSHT20 paired", "symmetric": "NNPDF3.1 symmetric"}
        band = np.sqrt(data["paired"]["sampling"]["variance_ratio_interval"])
        sampling.axhspan(*band, color="#e5eef4", label="Variance gate shown as standard deviations")
        for offset, name in zip((-0.09, 0.09), colours, strict=True):
            y = data[name]["published_error_over_parent_hessian_symmetric_error"]
            sampling.scatter(x+offset, y, label=tex[name], color=colours[name], zorder=3)
        sampling.set(ylim=(0.76, 1.25), xlabel="PDF axis or SLAC point", xticks=x, xticklabels=labels,
                     ylabel=r"$\sigma_{\mathrm{MC}}/\sigma_{\mathrm{Hess}}$")
        sampling.set_title("Hessian → MC sample standard deviations (256 replicas)", loc="left", fontsize=11)
        sampling.legend(loc="upper right", frameon=False, ncols=3, fontsize=9)

        for ax in (truncated, sampling):
            ax.axhline(1, color="#5f6570", linewidth=0.8, linestyle="--")
            ax.axvline(len(pdf_axes)-0.5, color="#a9b0b5", linewidth=0.7)
        for ax in (spectrum, truncated, sampling):
            ax.grid(axis="y", alpha=0.22)
            ax.set_axisbelow(True)
        for suffix in ("png", "svg"):
            fig.savefig(args.output/f"representation-checks.{suffix}", dpi=170)


if __name__ == "__main__":
    main()
