"""Expose verified native scan and R_O artifacts to reportengine."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportengine.figure import figure
from reportengine.table import table


@table
def hyperscan_trials(selection_dir: str):
    return pd.read_csv(Path(selection_dir)/"trials.csv").set_index("trial")


@table
def hyperscan_folds(selection_dir: str):
    subset=["trial","fold","held_datasets","held_points","train_points","validation_points","native_validation_divisor",
            "validation_chi2","held_chi2","retained_data_centered_chi2","native_fold_loss","stop_epoch","positivity"]
    return pd.read_csv(Path(selection_dir)/"folds.csv")[subset].set_index(["trial","fold"])


@table
def checked_overfit_summary(overfit_dir: str):
    return pd.read_csv(Path(overfit_dir)/"native-overfit-summary.csv",index_col=0)


@table
def shared_covariance_scores(comparison_file: str):
    result=json.loads(Path(comparison_file).read_text())
    return pd.DataFrame(result["fits"]).set_index("fit")


@table
def fits_replica_selection(fit_analysis: str):
    result=json.loads(Path(fit_analysis).read_text())
    return pd.DataFrame(
        [{"replica":r,"postfit member":m["postfit_member"],"veto":", ".join(m["failed_veto_checks"]),
          "validation":m["native"]["erf_vl"],"stop":m["stop"],"POS":m["native"]["pos_state"]}
         for r,m in result["members"].items()]).set_index("replica")


def array_expected_overfitting(overfit_dir: str):
    with np.load(Path(overfit_dir)/"overfit.npz") as result:
        return result["native_resamples"]


@figure
def plot_overfit_cross_matrix(overfit_dir: str):
    with np.load(Path(overfit_dir)/"overfit.npz") as result:
        a=result["native_network_matrix"]
        ids=result["original_replicas"]
    fig,ax=plt.subplots(figsize=(6.4,5.1),layout="constrained")
    colours=ax.imshow(a,cmap="viridis",interpolation="nearest")
    midpoint=(a.max()+a.min())/2
    for i,row in enumerate(a):
        for j,value in enumerate(row):
            ax.text(j,i,f"{value:.2f}",ha="center",va="center",
                    color="black" if value>midpoint else "white",
                    fontweight="bold" if i==j else "normal",fontsize=8)
    ax.set(xticks=np.arange(len(ids)),yticks=np.arange(len(ids)),xticklabels=ids,yticklabels=ids,
           xlabel="Pseudodata originating replica",ylabel="PDF originating replica",
           title=r"Validation cross-scores on each PDF's fixed mask")
    fig.colorbar(colours,ax=ax,label=r"$\chi^2/N_{\mathrm{val}}$")
    return fig
