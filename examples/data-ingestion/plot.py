"""Plot representative DIS Q2 slices and the data/theory ratios."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np


def plot(arrays, q2_values, output):
    x, q2, _ = arrays["kinematics"][arrays["kept_ids"]].T
    data = arrays["data"][arrays["kept_ids"]]
    central = arrays["rebuilt_predictions"][:, 0]
    experimental = arrays["rebuilt_experimental_sigma"]
    pdf = arrays["rebuilt_pdf_sigma"]
    figure = plt.figure(figsize=(11, 7.6), layout="constrained")
    grid = figure.add_gridspec(4, 3, height_ratios=(2.6, 1.05, 2.6, 1.05))
    first = None
    for slice_index, q2_value in enumerate(q2_values):
        row, col = divmod(slice_index, 3)
        axis = figure.add_subplot(grid[2 * row, col])
        ratio = figure.add_subplot(grid[2 * row + 1, col], sharex=axis)
        indices = np.flatnonzero(q2 == q2_value)
        if not len(indices):
            raise ValueError(f"Configured Q2={q2_value} has no retained points")
        i = indices[np.argsort(x[indices])]
        scatter = axis.errorbar(x[i], data[i], yerr=experimental[i], fmt="o", ms=3.2, color="#213044",
                                lw=0.8, label=r"H1 + ZEUS, marginal experimental $1\sigma$")
        line, = axis.plot(x[i], central[i], color="#006d77", lw=1.5, label="NNPDF4.0 NLO member 0")
        band = axis.fill_between(x[i], central[i] - pdf[i], central[i] + pdf[i], color="#83c5be",
                                 alpha=0.45, linewidth=0, label="Replica standard deviation")
        if first is None:
            first = (scatter, line, band)
        axis.set(xscale="log", title=rf"$Q^2={q2_value:g}\,\mathrm{{GeV}}^2$")
        ratio.axhline(1, color="#006d77", lw=1)
        ratio.fill_between(x[i], 1 - pdf[i] / central[i], 1 + pdf[i] / central[i],
                           color="#83c5be", alpha=0.45, linewidth=0)
        ratio.errorbar(x[i], data[i] / central[i], yerr=experimental[i] / central[i],
                       fmt="o", ms=3.2, color="#213044", lw=0.8)
        ratio.set(xscale="log", xlabel=r"$x_{\mathrm{Bj}}$")
        log_span = np.log10(x[i[-1]] / x[i[0]])
        ticks_per_decade = (1, 5) if log_span < 1.8 else (1,)
        ratio.xaxis.set_major_locator(LogLocator(base=10, subs=ticks_per_decade, numticks=8))
        ratio.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ratio.xaxis.set_minor_formatter(NullFormatter())
        axis.tick_params(axis="x", which="both", labelbottom=False)
        axis.grid(alpha=0.16)
        ratio.grid(alpha=0.16)
        if col == 0:
            axis.set_ylabel(r"$\sigma^+_{r,\mathrm{NC}}$")
            ratio.set_ylabel("Data / theory")
    figure.suptitle(r"H1 + ZEUS inclusive NC $e^+p$ DIS, $\sqrt{s}=318~\mathrm{GeV}$", fontsize=14)
    figure.legend(handles=first, loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    for suffix in (".pdf", ".png"):
        path = output.with_suffix(suffix)
        with path.open("xb") as stream:
            figure.savefig(stream, format=suffix[1:], dpi=170)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("arrays", "checks", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    q2_values = json.loads(args.checks.read_text())["plot_q2_GeV2"]
    with np.load(args.arrays) as arrays:
        plot(arrays, q2_values, args.output)


if __name__ == "__main__":
    main()
