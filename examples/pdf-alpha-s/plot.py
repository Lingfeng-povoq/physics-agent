"""Plot the native up/down components after the bundle checks have passed."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with args.table.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    scale = np.abs([float(row["central"]) for row in rows])
    if not np.all(scale > 0):
        raise ValueError("A relative error plot requires nonzero replica means")
    labels = [row["observable"].replace("gg-", r"$gg$, ").replace("-GeV", " GeV") for row in rows]
    y = np.arange(len(rows))
    with plt.rc_context({"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none"}):
        fig, ax = plt.subplots(figsize=(7.8, 4.9), layout="constrained")
        for offset,key,label,colour in (
            (-0.20,"pdf","PDF","#12608c"),
            (0,"alpha_s",r"PDF response to $\alpha_s$","#ad4e25"),
            (0.20,"total","Combined","#252b31"),
        ):
            minus = 100*np.array([float(r[f"{key}_minus"]) for r in rows])/scale
            plus = 100*np.array([float(r[f"{key}_plus"]) for r in rows])/scale
            ax.errorbar(np.zeros(len(rows)), y+offset, xerr=[minus,plus], fmt="none",
                        capsize=2.7, color=colour, linewidth=1.8, label=label)
        ax.axvline(0, color="#75828a", linewidth=0.8)
        ax.axhline(len(rows)-2.5, color="#b3b9be", linewidth=0.75)
        ax.set(yticks=y, yticklabels=labels, xlabel="Down / up uncertainty (% of |replica mean|)",
               title=r"NNPDF3.1 NNLO with $\alpha_s(M_Z)=0.117,\ 0.119$ variations")
        ax.set_ylim(len(rows)-0.25,-0.65)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5,-0.18), ncol=3, frameon=False)
        for ext in ("png","svg"):
            fig.savefig(args.output/f"pdf-alpha-s-components.{ext}", dpi=180)


if __name__ == "__main__":
    main()
