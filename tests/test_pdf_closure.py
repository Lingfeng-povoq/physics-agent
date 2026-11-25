import numpy as np
import pytest

from physics_agent.tools.pdf_closure import closure_diagnostics


def test_closure_estimators_use_explicit_covariance_axis_and_different_denominators():
    result = closure_diagnostics(
        [[2, 4], [4, 6], [6, 8]], [3, 1], [2, 5], [[9, 0], [0, 4]],
        point_ids=("x", "y"), member_ids=(2, 5, 9), covariance_ids=("y", "x"),
        covariance_label="fixed t0",
    )
    assert result.npoints == 2 and result.member_ids == (2, 5, 9)
    np.testing.assert_allclose(result.mean, [4, 6])
    np.testing.assert_allclose(result.sample_stddev, [2, 2])
    np.testing.assert_allclose(result.sample_covariance, [[4, 4], [4, 4]])
    np.testing.assert_allclose(result.correlation, np.ones((2, 2)))
    assert np.linalg.matrix_rank(result.sample_covariance) == 1
    assert result.bias == pytest.approx((1/4 + 25/9)/2)
    assert result.variance == pytest.approx((4/4 + 4/9)/3)
    assert result.delta_chi2 == pytest.approx((4/4 + 1/9 - 1/4 - 16/9)/2)


def test_closure_uses_positive_definite_reference_and_masks_constant_correlation():
    arguments = dict(point_ids=(3, 4), member_ids=(1, 2), covariance_ids=(3, 4),
                     covariance_label="fixed")
    with pytest.raises(ValueError, match="positive definite"):
        closure_diagnostics([[2, .1], [2, .2]], [1, 0], [2, 0], [[1, 1], [1, 1]], **arguments)
    result = closure_diagnostics([[2, .1], [2, .2]], [1, 0], [2, 0], np.eye(2), **arguments)
    assert np.isnan(result.correlation[0]).all()
    assert result.correlation[1,1] == pytest.approx(1.)
    with pytest.raises(ValueError, match="match exactly"):
        closure_diagnostics([[1, 0], [2, 0]], [1, 0], [2, 0], np.eye(2),
                            **(arguments | {"covariance_ids": (3, 30)}))
