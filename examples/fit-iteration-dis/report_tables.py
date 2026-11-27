"""Supplementary validphys report providers backed by checked 4.3 arrays."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from reportengine.figure import figure
from reportengine.table import table
from validphys.fitdata import print_different_variants as native_compare_variants


@table
def print_different_variants(fits, test_for_same_variants):
    """Keep the native result in the table contract when variants coincide."""
    result = native_compare_variants(fits, test_for_same_variants)
    if isinstance(result, str):
        return pd.DataFrame({"Selection": [result]}, index=["Variant comparison"])
    return result


@table
def common_fit_scores(comparison_dir: str):
    return pd.read_csv(Path(comparison_dir)/"common-scores.csv").set_index("dataset")


@table
def fit_replica_checks(comparison_dir: str):
    table_data = pd.read_csv(Path(comparison_dir)/"training-veto.csv", keep_default_na=False)
    return table_data.set_index(["round","replica"])


@table
def fit_iteration_stability(comparison_dir: str):
    data = json.loads((Path(comparison_dir)/"comparison.json").read_text())["stability"]
    return pd.DataFrame(
        {metric: {"value":value,"limit":data["limits"][metric+"_max"],"passed":data["passed"][metric]}
         for metric,value in data["measurements"].items()}
    ).T


@table
def fit_t0_changes(comparison_dir: str):
    summary = json.loads((Path(comparison_dir)/"comparison.json").read_text())["t0_update"]
    return pd.Series(summary, name="value").to_frame()


@table
def iterated_exponent_bounds(iteration_dir: str):
    data = json.loads((Path(iteration_dir)/"card-diff.json").read_text())
    item = next(r for r in data["changes"] if r["path"] == ["fitting","basis"])
    rows = []
    for first,second in zip(item["round1"],item["round2"],strict=True):
        assert first["fl"] == second["fl"]
        rows.append({"flavour":first["fl"],
                     "round1 small-x":str(first["smallx"]), "round2 small-x":str(second["smallx"]),
                     "round1 large-x":str(first["largex"]), "round2 large-x":str(second["largex"])})
    return pd.DataFrame(rows).set_index("flavour")


@figure
def plot_common_dis_residuals(comparison_dir: str):
    data = pd.read_csv(Path(comparison_dir)/"points.csv")
    groups = list(data.groupby("dataset",sort=False))
    fig, panels = plt.subplots(len(groups),1,figsize=(9,2.5*len(groups)+0.65),squeeze=False,
                              layout="constrained")
    for ax,(name,group) in zip(panels[:,0],groups,strict=True):
        for key,colour in (("round1","#1b688e"),("round2","#ac4f2b")):
            ax.scatter(group["point"],(group[key]-group["value"])/group["sigma"],s=9,alpha=.72,
                       color=colour,label=key.replace("round","Round "))
        ax.axhline(0,color="#445963",linewidth=.8)
        ax.axhspan(-1,1,color="#cfdbdf",alpha=.36)
        ax.set(title=name,xlabel="Original point ID",ylabel=r"(theory − data) / $\sqrt{C_{ii}}$")
        ax.grid(axis="y",alpha=.20)
    panels[0,0].legend(loc="best")
    return fig
