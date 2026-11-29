"""Guard the point identity used to permute a joint covariance."""

from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("validphys")

from physics_agent.tools.native_grouping import grouped_experimental_covariance, grouped_point_axis


def test_joint_covariance_keeps_cross_group_entries_with_original_ids():
    # A native no-cuts data spec enumerates the full original dataset axis.
    datasets = [SimpleNamespace(name=name, cuts=None, commondata=SimpleNamespace(ndata=n))
                for name, n in (("A", 2), ("B", 1))]
    data = SimpleNamespace(name="data", datasets=datasets)
    index = pd.MultiIndex.from_tuples([("g", "B", 0), ("h", "A", 0), ("h", "A", 1)],
                                      names=["group", "dataset", "id"])
    matrix = np.array([[3.0, .1, .2], [.1, 4.0, .3], [.2, .3, 5.0]])
    result = grouped_experimental_covariance(data, matrix, index)
    assert result.index.equals(index) and result.columns.equals(index)
    np.testing.assert_array_equal(result, [[5.0, .2, .3], [.2, 3.0, .1], [.3, .1, 4.0]])
    with pytest.raises(ValueError, match="keys do not match"):
        grouped_experimental_covariance(data, matrix, index.set_levels(["A", "C"], level="dataset"))


def test_display_groups_cannot_duplicate_a_point():
    index = pd.MultiIndex.from_tuples([("g", "A", 0), ("h", "A", 0)],
                                      names=["group", "dataset", "id"])
    with pytest.raises(ValueError, match="unique"):
        grouped_point_axis(index)
