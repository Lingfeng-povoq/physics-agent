import json

import numpy as np
import pytest
from scipy.optimize import least_squares
from scipy.stats import norm

from physics_agent.tools.dataset_comparison import ExperimentalData, MemberPredictions
from physics_agent.tools.pdf_derived import Ensemble, MemberValues
from physics_agent.tools.pdf_profiling import HessianBasis, profile_dataset
from physics_agent.tools.pdf_statistics import ONE_SIGMA_CL


def problem(kind, center, jacobian, data, cov, *, steps=None, even=None, cl=ONE_SIGMA_CL):
    center, jacobian = np.array(center), np.array(jacobian)
    n, d = jacobian.shape
    ensemble = Ensemble(f"fixture:{kind}", 1 + d * (2 if kind == "hessian" else 1), kind, cl)
    basis = HessianBasis(ensemble, tuple(steps) if steps is not None else (1.,)*d, "explicit fixture coordinates")
    ids, member_ids = tuple(range(20, 20 + n)), tuple(range(ensemble.size))
    displaced = jacobian * basis.native_steps
    if kind == "symmhessian":
        values = np.column_stack((center, center[:, None] + displaced))
    else:
        even = np.zeros_like(jacobian) if even is None else np.asarray(even)
        quad = even * np.square(basis.native_steps)
        values = np.empty((n, ensemble.size))
        values[:, 0] = center
        values[:, 1::2] = center[:, None] + displaced + quad
        values[:, 2::2] = center[:, None] - displaced + quad
    return (ExperimentalData("data:fixture", ids, data, ids, cov, "fixed covariance fixture"),
            MemberPredictions("data:fixture", ensemble, ids, member_ids, values), basis)


def run(problem_, penalty, **kwargs):
    return profile_dataset(*problem_, penalty=penalty, penalty_label="explicit fixture precision", **kwargs)


@pytest.mark.parametrize("kind", ["symmhessian", "hessian"])
def test_no_information_recovers_prior(kind):
    args = problem(kind, [1., 2.], [[0., 0.], [0., 0.]], [2., 2.], [[1., 0.4], [0.4, 2.]])
    penalty = [[1.4, .2], [.2, 1.3]]
    fit = run(args, penalty)
    np.testing.assert_allclose(fit.parameter_shift, 0, atol=1e-14)
    np.testing.assert_allclose(fit.posterior_parameter_covariance, np.linalg.inv(penalty))
    np.testing.assert_allclose(fit.posterior_prediction, [1., 2.])
    assert fit.penalty_chi2 == pytest.approx(0)
    assert fit.objective == pytest.approx(fit.prior_data_chi2)


@pytest.mark.parametrize("kind", ["symmhessian", "hessian"])
def test_known_correlated_update_and_unobserved_direction(kind):
    args = problem(kind, [0, 0], [[1, 0], [0, 0]], [2, 1], [[2, 1], [1, 2]], steps=[2, 3])
    fit = run(args, np.eye(2))
    assert fit.basis.member_directions == (((1,), (2,)) if kind == "symmhessian" else ((1, 2), (3, 4)))
    np.testing.assert_allclose(fit.response_matrix, [[1, 0], [0, 0]])
    np.testing.assert_allclose(fit.parameter_shift, [.6, 0], atol=1e-14)
    np.testing.assert_allclose(fit.posterior_parameter_covariance, [[.6, 0], [0, 1]], atol=1e-14)
    assert fit.prior_data_chi2 == pytest.approx(2)
    assert fit.posterior_data_chi2 == pytest.approx(1.04)
    assert fit.penalty_chi2 == pytest.approx(.36)
    assert fit.objective == pytest.approx(1.4)
    json.dumps(fit.as_dict(), allow_nan=False)


@pytest.mark.parametrize("kind", ["symmhessian", "hessian"])
def test_independent_optimizer_and_axis_reordering(kind):
    j = np.array([[1., .3], [.2, 1.], [-.4, .8]])
    cov = np.array([[2., .3, .1], [.3, 2., .4], [.1, .4, 1.]])
    penalty = np.array([[2., .25], [.25, 1.2]])
    data, pred, basis = problem(kind, [3, 2, 1], j, [4, 1, 2], cov, steps=[1.5, .8])
    wanted = run((data, pred, basis), penalty)
    d = data.values - np.array([3, 2, 1])
    lc, lp = np.linalg.cholesky(cov), np.linalg.cholesky(penalty)
    independent = least_squares(lambda z: np.r_[np.linalg.solve(lc, d-j@z), lp.T@z], np.zeros(2))
    expected_cov = np.linalg.inv(penalty + j.T @ np.linalg.solve(cov, j))
    np.testing.assert_allclose(wanted.parameter_shift, independent.x, atol=2e-8)
    np.testing.assert_allclose(wanted.posterior_parameter_covariance, expected_cov, atol=1e-12)
    assert wanted.objective == pytest.approx(2 * independent.cost)
    other = MemberPredictions(pred.dataset_identity, pred.ensemble, pred.point_ids[::-1],
                              pred.member_ids[::-1], pred.values[::-1, ::-1])
    other_data = ExperimentalData(data.identity, data.point_ids, data.values, data.point_ids[::-1],
                                  cov[::-1, ::-1], data.covariance_label)
    recovered = run((other_data, other, basis), penalty[::-1, ::-1], penalty_direction_ids=(2, 1))
    np.testing.assert_allclose(recovered.parameter_shift, wanted.parameter_shift)
    np.testing.assert_allclose(recovered.posterior_parameter_covariance, wanted.posterior_parameter_covariance)
    assert recovered.point_ids == wanted.point_ids


def test_gaussian_cl_conversion_and_explicit_penalty_are_separate():
    ensemble = Ensemble("fixture:90", 3, "symmhessian", 90)
    basis = HessianBasis.gaussian_sigma(ensemble)
    np.testing.assert_allclose(basis.native_steps, [norm.ppf(.95)] * 2)
    assert basis.gaussian_coordinate_cl == ONE_SIGMA_CL
    data = ExperimentalData("fixture:noif", (4,), [2.], (4,), [[1.]], "fixed covariance")
    pred = MemberPredictions(data.identity, ensemble, (4,), (0, 1, 2), [[0, norm.ppf(.95), 0]])
    fit = run((data, pred, basis), np.diag([3., 2.]))
    assert fit.response_matrix[0, 0] == pytest.approx(1)
    assert fit.parameter_shift[0] == pytest.approx(.5)
    assert fit.prior_parameter_covariance[1, 1] == pytest.approx(.5)


def test_paired_even_and_native_step_diagnostics_are_noninvasive():
    args = problem("hessian", [0], [[1, 0]], [6], [[1]], even=[[.75, 1.]])
    fit = run(args, np.eye(2))
    assert fit.diagnostics["native_steps_exceeded"] == [1]
    assert fit.diagnostics["paired_native_step_even_fractions"] == pytest.approx([.75, None])
    assert fit.diagnostics["large_even_response_directions"] == [1, 2]
    assert fit.diagnostics["large_even_response_at_profile"]
    assert fit.posterior_prediction[0] == pytest.approx(3)
    assert fit.diagnostics["paired_even_shift_at_profile"] == pytest.approx([6.75])
    vals = MemberValues(fit.basis.ensemble, {0: 2., 1: 3.75, 2: 1.75, 3: 2.5, 4: 2.5})
    propagated = fit.propagate({"derived": vals})
    assert propagated["posterior_center"] == pytest.approx([5.])
    assert propagated["posterior_sigma"] == pytest.approx([1 / np.sqrt(2)])
    assert propagated["paired_even_shift_diagnostic"] == pytest.approx([6.75])


@pytest.mark.parametrize("penalty,pattern", [
    ([[1., 2.], [2., 1.]], "positive definite"),
    ([[1., .1], [.5, 1.]], "symmetric"),
    ([[1.]], "shape"),
    ([[1., 0], [0, np.nan]], "nonfinite"),
])
def test_reject_invalid_penalty(penalty, pattern):
    args = problem("hessian", [0], [[1, 0]], [6], [[1]])
    with pytest.raises(ValueError, match=pattern):
        run(args, penalty)


def test_reject_unsupported_representation_covariance_and_foreign_basis():
    with pytest.raises(ValueError, match="Hessian"):
        HessianBasis.gaussian_sigma(Ensemble("other", 3, "replicas"))
    with pytest.raises(ValueError, match="positive definite"):
        problem("symmhessian", [1, 1], [[1], [1]], [2, 3], [[1, 2], [2, 1]])
    data, pred, basis = problem("symmhessian", [0], [[1]], [2], [[1]])
    with pytest.raises(ValueError, match="same verified"):
        profile_dataset(data, pred, HessianBasis(Ensemble("foreign", 2, "symmhessian", ONE_SIGMA_CL), (1.,), "other"),
                        penalty=[[1]], penalty_label="test")
    with pytest.raises(ValueError, match="Penalty direction"):
        run((data, pred, basis), [[1]], penalty_direction_ids=(3,))
    other = ExperimentalData("wrong", data.point_ids, data.values, data.point_ids, [[1]], "fixed")
    with pytest.raises(ValueError, match="identities"):
        run((other, pred, basis), [[1]])
    fit = run((data, pred, basis), [[1]])
    with pytest.raises(ValueError, match="same verified"):
        fit.propagate({"test": MemberValues(Ensemble("other", 2, "symmhessian", ONE_SIGMA_CL), {0: 1, 1: 2})})
    assert not fit.diagnostics["paired_even_response_available"]
