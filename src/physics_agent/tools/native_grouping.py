"""Point coverage actions for the native validphys reportengine graph."""

import matplotlib.pyplot as plt
from reportengine.figure import figure
from reportengine.table import table


@table
def grouped_point_axis(groups_index):
    """Retained native points, in display order, with original CommonData IDs."""
    axis = groups_index.to_frame(index=False)
    if axis.empty or axis.duplicated(["dataset", "id"]).any():
        raise ValueError("Expected a nonempty axis with unique (dataset, id) keys")
    return axis.rename(columns={"id": "point_id"}).rename_axis("position")


@table
def grouped_point_counts(grouped_point_axis):
    """Counts per native metadata group, in order of first appearance."""
    return grouped_point_axis.groupby("group", sort=False).size().rename("points").to_frame()


@figure
def plot_grouped_point_counts(grouped_point_counts):
    """Display exactly the counts exported by grouped_point_counts."""
    counts = grouped_point_counts["points"]
    fig, ax = plt.subplots(layout="constrained")
    ax.bar(counts.index, counts, color="#346488")
    ax.set(ylabel="Retained data points")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    return fig


@table
def grouped_experimental_covariance(data, dataset_inputs_covmat_from_systematics, groups_index):
    """Reindex one joint experimental covariance onto the display point axis."""
    import numpy as np
    import pandas as pd
    from validphys import results

    original = results.groups_index([data]).droplevel("group")
    display = groups_index.droplevel("group")
    if not original.is_unique or not display.is_unique or len(original) != len(display):
        raise ValueError("Covariance and display axes must contain the same unique point keys")
    permutation = original.get_indexer(display)
    if (permutation < 0).any():
        raise ValueError("Display point keys do not match the joint covariance axis")
    covariance = dataset_inputs_covmat_from_systematics
    if covariance.shape != (len(original), len(original)):
        raise ValueError("Joint covariance shape does not match its native point axis")
    return pd.DataFrame(covariance[np.ix_(permutation, permutation)],
                        index=groups_index, columns=groups_index)
