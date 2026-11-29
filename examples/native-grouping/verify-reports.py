"""Check native report tables, plots and covariance against the retained data."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from reportengine.utils import yaml_safe

from physics_agent.tools.native_grouping import plot_grouped_point_counts
from physics_agent.tools.nnpdf import local_api


def read_report(directory, history):
    axis = pd.read_csv(directory / "tables/grouped_point_axis.csv", sep="\t", index_col="position")
    counts = pd.read_csv(directory / "tables/grouped_point_counts.csv", sep="\t", index_col="group")
    card = yaml_safe.load((directory / "input/runcard.yaml").read_text())
    inputs = card["dataset_inputs"]
    # Derive expected point order from the input card and archived original point IDs.
    groups = {}
    for entry in inputs:
        name = entry["dataset"]
        group = entry.get("custom_group") if card.get("metadata_group") == "custom_group" else (
            np.unique(history["group"][history["dataset"] == name]).item()
        )
        points = history[f"{name}.point_id"]
        commondata = local_api().commondata(dataset_input=entry).load()
        # CommonData central values use its own (one-based) pandas index.
        all_values = commondata.central_values.to_numpy()
        np.testing.assert_array_equal(all_values[points], history["data"][history["dataset"] == name])
        groups.setdefault(group, []).extend((group, name, point) for point in points)

    expected = pd.DataFrame([row for rows in groups.values() for row in rows], columns=axis.columns)
    expected.index.name = "position"
    pd.testing.assert_frame_equal(axis, expected)
    expected_counts = pd.DataFrame({"points": [len(rows) for rows in groups.values()]},
                                   index=pd.Index(groups, name="group"))
    pd.testing.assert_frame_equal(counts, expected_counts)

    fig = plot_grouped_point_counts(counts)
    try:
        np.testing.assert_array_equal([p.get_height() for p in fig.axes[0].patches], counts["points"])
        assert [p.get_text() for p in fig.axes[0].get_xticklabels()] == counts.index.tolist()
    finally:
        import matplotlib.pyplot as plt

        plt.close(fig)
    html = (directory / "index.html").read_text()
    for relative in ("figures/plot_grouped_point_counts.png", "tables/grouped_point_counts.csv",
                     "tables/grouped_point_axis.csv"):
        assert (directory / relative).stat().st_size > 0 and relative in html
    return axis, counts["points"].to_dict()


def read_covariance(directory, axis):
    matrix = pd.read_csv(directory / "tables/grouped_experimental_covariance.csv", sep="\t", header=[0, 1, 2],
                         index_col=[0, 1, 2])
    keys = list(axis.itertuples(index=False, name=None))
    assert list(matrix.index) == keys
    assert [(group, dataset, int(point)) for group, dataset, point in matrix.columns] == keys
    return matrix.to_numpy()


def test_permutation(experiment_dir, target_dir, baseline, grouped, history, publication, output):
    identity = ["dataset", "point_id"]
    old, new = [pd.MultiIndex.from_frame(frame[identity]) for frame in (baseline, grouped)]
    assert old.is_unique and new.is_unique and set(old) == set(new)
    permutation = old.get_indexer(new)
    historical_axis = pd.MultiIndex.from_arrays([history["dataset"], history["point_id"]])
    to_history = historical_axis.get_indexer(old)
    assert (to_history >= 0).all() and not np.array_equal(permutation, np.arange(len(old)))
    assert len(old) == len(historical_axis) and historical_axis.is_unique

    native_original = read_covariance(experiment_dir, baseline)
    native_grouped = read_covariance(target_dir, grouped)
    ix = np.ix_(permutation, permutation)
    np.testing.assert_allclose(native_grouped, native_original[ix], rtol=0, atol=1e-17)

    np.testing.assert_array_equal(publication["data"], history["data"])
    np.testing.assert_allclose(publication["covariance"], history["covariance"], atol=1e-14, rtol=1e-11)
    fixed = history["covariance"][np.ix_(to_history, to_history)]
    residual = (history["data"] - publication["published_data_predictions"][0])[to_history]
    fixed_grouped, residual_grouped = fixed[ix], residual[permutation]

    def chi2(r, matrix):
        w = np.linalg.solve(np.linalg.cholesky(matrix), r)
        return float(w @ w)

    def compare(original, reordered):
        before = chi2(residual, original)
        after = chi2(residual_grouped, reordered)
        np.testing.assert_allclose(before, after, atol=2e-12, rtol=0)
        names = grouped["group"].to_numpy()
        selectors = [names == name for name in pd.unique(names)]
        marginals = [chi2(residual_grouped[take], reordered[np.ix_(take, take)]) for take in selectors]
        return dict(before=before, after=after, per_point=after / len(residual),
                    marginal_by_group=dict(zip(pd.unique(names), marginals, strict=True)),
                    cross_group_nonzero_entries=int(np.count_nonzero(reordered[names[:, None] != names])))

    fixed_summary = compare(fixed, fixed_grouped)
    assert fixed_summary["cross_group_nonzero_entries"] > 0
    native_summary = compare(native_original, native_grouped)
    assert native_summary["cross_group_nonzero_entries"] > 0
    np.testing.assert_allclose(fixed_summary["per_point"], 2.0453319980, atol=5e-10, rtol=0)
    grouped.assign(experiment_position=permutation, historical_position=to_history[permutation]).to_csv(
        output / "point-permutation.csv", index_label="custom_position"
    )
    np.savez_compressed(output / "covariance-permutation.npz", permutation=permutation,
                        native_original=native_original, native_grouped=native_grouped,
                        fixed_t0_original=fixed, fixed_t0_grouped=fixed_grouped,
                        residual_original=residual, residual_grouped=residual_grouped)
    return {"native_data_centred": native_summary, "archived_fixed_t0": fixed_summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("groups", "history", "publication", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with np.load(args.history) as archive:
        history = dict(archive)
    with np.load(args.publication) as archive:
        publication = dict(archive)
    experiment, target, alternate = (args.groups / name for name in ("experiment", "target", "observable"))
    base, base_counts = read_report(experiment, history)
    grouped, grouped_counts = read_report(target, history)
    _, alternate_counts = read_report(alternate, history)
    args.output.mkdir()
    checks = test_permutation(experiment, target, base, grouped, history, publication, args.output)
    checks["counts"] = dict(experiment=base_counts, target=grouped_counts, alternate=alternate_counts)
    (args.output / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
