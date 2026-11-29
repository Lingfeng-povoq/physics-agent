"""Create the signed helicity, data comparison and truncated-moment figures."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np


def write_csv(path, fields, rows):
    with path.open("x", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(fields)
        writer.writerows(rows)


def make(analysis, publication, out):
    out.mkdir()
    network = json.loads((analysis / "network-validation.json").read_text())
    release = json.loads((publication / "publication.json").read_text())
    with np.load(analysis / "inputs.npz") as inputs, np.load(publication / "publication.npz") as pub:
        x = pub["off_node_x"]
        # Saved flavour axis: sbar, ubar, dbar, d, u, s, g.
        curves = pub["off_node_curves"][0]
        prior = pub["off_node_prior"][0]
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
        for ax, (label, ids) in zip(axes.flat, [
            (r"$x\Delta u^+$", [1, 4]), (r"$x\Delta d^+$", [2, 3]),
            (r"$x\Delta s^+$", [0, 5]), (r"$x\Delta g$", [6]),
        ], strict=True):
            values = curves[:, ids].sum(axis=1)
            ax.axhline(0, color="0.6", linewidth=.75)
            for i, y in enumerate(values[1:], 1):
                ax.plot(x, y, color="#497eab", alpha=.55, linewidth=1,
                        label="Accepted members" if i == 1 else None)
            ax.plot(x, values[0], color="#113a59", label="4.7b member 0")
            ax.plot(x, prior[ids].sum(axis=0), "--", color="#a24b29", label="NNPDFpol11 member 0")
            ax.set(xscale="log", xlabel="$x$", ylabel=label)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle("Signed helicity PDFs at Q = 1 GeV")
        fig.savefig(out / "signed-helicity.png", dpi=180)
        plt.close(fig)

        datasets = inputs["dataset"]
        data = inputs["data"]
        sigma = np.diag(inputs["covariance"])**.5
        y = pub["published_data_predictions"]
        t0 = pub["prior_data_predictions"]
        names = list(dict.fromkeys(datasets))
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
        for ax, name in zip(axes.flat, names, strict=True):
            keep = datasets == name
            x = inputs[f"{name}.kine_x"]
            ax.errorbar(x, data[keep], yerr=sigma[keep], fmt="o", markersize=3, color=".25",
                        label=r"Data with $\sqrt{C_{ii}^{t_0}}$")
            ax.scatter(x, y[0, keep], marker="s", s=16, color="#113a59", label="4.7b member 0")
            ax.scatter(x, t0[keep], marker="x", s=20, color="#a24b29", label="NNPDFpol11 member 0")
            ax.axhline(0, color="0.65", linewidth=.75)
            ax.set(xscale="log", xlabel="$x$",
                   ylabel="$g_1/F_1$" if "RATIO" in name else "$g_1$", title=name)
            ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5), numticks=8))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda tick, _: f"{tick:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
        axes[0, 0].legend(fontsize=8)
        fig.savefig(out / "dis-data-comparison.png", dpi=180)
        plt.close(fig)
        write_csv(out / "dis-data-comparison.csv",
                  ["dataset", "point_id_0based", "x", "Q2_GeV2", "data", "t0_sigma",
                   "NNPDFpol11_member0", *[f"release_member_{j}" for j in range(len(y))]],
                  ([d, i, inputs[f"{d}.kine_x"][list(inputs[f"{d}.point_id"]).index(i)],
                    inputs[f"{d}.kine_q2"][list(inputs[f"{d}.point_id"]).index(i)],
                    data[k], sigma[k], t0[k], *y[:, k]]
                   for k, (d, i) in enumerate(zip(datasets, inputs["point_id"], strict=True))))

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    colors = ["#173856", "#a04b2e", "#826234", "#35684b"]
    moment_rows = []
    for rec, color in zip(network, colors, strict=True):
        replica = rec["replica"]
        moments = rec["continuous_first_moments"]
        rows = [next(item for item in moments if item["xmin"] == lower and item["xmax"] == .95)
                for lower in (1e-6, 1e-4, .001, .01)]
        x = np.array([row["xmin"] for row in rows])
        values = np.array([row["first_moments"] for row in rows])
        for j, (ax, label) in enumerate(zip(axes.flat, [r"$\Delta T_3$", r"$\Delta T_8$",
                                                        r"$\Delta\Sigma$", r"$\Delta g$"], strict=True)):
            ax.plot(x, values[:, j], "o-", markersize=3, color=color, label=f"Original {replica}")
            if j < 2:
                ax.axhline(rec["training_targets"][j], color=color, alpha=.5, linestyle=":")
            ax.set(xscale="log", xlabel=r"$x_{\mathrm{min}}$", ylabel=label)
        for row in rec["continuous_first_moments"]:
            moment_rows.append([replica, row["xmin"], row["xmax"], *row["first_moments"], *row["mesh_change"]])
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Q = 1 GeV first moments up to x = 0.95. Dotted lines mark TSR draws.")
    fig.savefig(out / "moment-cutoff.png", dpi=180)
    plt.close(fig)
    write_csv(out / "first-moments.csv",
              ["original_replica", "xmin", "xmax", "T3", "T8", "singlet", "g",
               "mesh_delta_T3", "mesh_delta_T8", "mesh_delta_singlet", "mesh_delta_g"], moment_rows)
    write_csv(out / "fit-scores-and-veto.csv",
              ["original_replica", "trained_points", "validation_points", "best_epoch", "stop_epoch",
               "training_chi2_per_point", "validation_chi2_per_point", "experimental_chi2_per_point",
               "pos_state", "published", "T3_draw", "T8_draw", "T3_native_grid", "T8_native_grid"],
              ([r["replica"], r["training_points"], len(datasets)-r["training_points"],
               r["native"]["best_epoch"], r["native"]["stop_epoch"], *r["restored_chi2_per_point"],
               r["native"]["pos_state"], r["replica"] in dict(release["member_mapping"]).values(),
               *r["training_targets"], *r["native_grid_first_moments"][:2]] for r in network))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("analysis", "publication", "output"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    make(args.analysis, args.publication, args.output)
