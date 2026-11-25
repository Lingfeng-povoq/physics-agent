import json
import math

import numpy as np
import pytest

from physics_agent.tools.pdf_derived import Ensemble, MemberValues
from physics_agent.tools.pdf_reweighting import ReplicaPosterior


def obs(values, identity='prior:A', error_type='replicas'):
    return MemberValues(Ensemble(identity, len(values), error_type,
                                None if error_type == 'replicas' else 90), dict(enumerate(values)))


@pytest.mark.parametrize('method', ['gaussian_vector', 'nnpdf_chi'])
def test_equal_weights_and_exclusion(method):
    p = ReplicaPosterior(obs([0, 4, 4, 4]), n_data=3, likelihood=method)
    assert p.probabilities == pytest.approx([1/3]*3)
    d = p.diagnostics()
    assert d['n_prior_replicas'] == 3
    assert d['entropy_effective_replicas'] == pytest.approx(3)
    assert d['kish_effective_replicas'] == pytest.approx(3)
    s = p.summarize(obs([999, 1, 2, 3]))
    assert s['prior_member0'] == 999
    assert s['prior_mean'] == s['posterior_mean'] == 2
    assert s['posterior_std'] == pytest.approx(np.std([1,2,3]))


@pytest.mark.parametrize('method', ['gaussian_vector', 'nnpdf_chi'])
def test_formula_and_weighted_moments(method):
    chi = np.array([1., 4., 9., 25.])
    p = ReplicaPosterior(obs([3, *chi]), n_data=5, likelihood=method)
    w = np.exp(-chi/2)*(chi**2 if method == 'nnpdf_chi' else 1)
    w /= w.sum()
    np.testing.assert_allclose(p.probabilities, w, atol=1e-15, rtol=1e-13)
    a, b = np.array([-2., 1., 4., 10.]), np.array([3., 4., 1., -9.])
    x, y = obs([0, *a]), obs([0, *b])
    mu, mv = w @ a, w @ b
    s = p.summarize(x)
    assert s['posterior_mean'] == pytest.approx(mu)
    assert s['posterior_std'] == pytest.approx(np.sqrt(w @ (a-mu)**2))
    assert p.covariance(x, y) == pytest.approx(w @ ((a-mu)*(b-mv)))
    assert p.diagnostics()['entropy_effective_replicas'] == pytest.approx(np.exp(-w @ np.log(w)))
    assert p.diagnostics()['kish_effective_replicas'] == pytest.approx(1/(w @ w))
    json.dumps(p.as_dict(), allow_nan=False)


def test_gaussian_exact_zero_and_log_stability():
    p = ReplicaPosterior(obs([1, 0, 2000, 2001]), n_data=4, likelihood='gaussian_vector')
    assert p.probabilities == (1., 0., 0.)
    assert p.diagnostics()['underflow_zero_weight_members'] == [2,3]
    assert p.diagnostics()['exact_zero_likelihood_members'] == []
    assert p.diagnostics()['entropy_effective_replicas'] == 1
    assert p.quantiles(obs([99, 7, 2, 3]), [0, .5, 1]) == {0:7,.5:7,1:7}
    a = ReplicaPosterior(obs([0, 10000, 10002]), n_data=1, likelihood='gaussian_vector')
    b = ReplicaPosterior(obs([0, 0, 2]), n_data=1, likelihood='gaussian_vector')
    assert a.probabilities == b.probabilities


def test_nnpdf_zero_shell_and_single_point():
    p = ReplicaPosterior(obs([1, 0, 2]), n_data=3, likelihood='nnpdf_chi')
    assert p.probabilities == (0., 1.)
    assert p.diagnostics()['exact_zero_likelihood_members'] == [1]
    assert p.relative_log_weights[0] is None
    json.dumps(p.as_dict(), allow_nan=False)
    a = ReplicaPosterior(obs([1, 0, 2]), n_data=1, likelihood='nnpdf_chi')
    b = ReplicaPosterior(obs([1, 0, 2]), n_data=1, likelihood='gaussian_vector')
    assert a.probabilities == b.probabilities
    with pytest.raises(ValueError):
        ReplicaPosterior(obs([1, 0, 0]), n_data=3, likelihood='nnpdf_chi')


def test_quantile_step_and_covariance():
    p = ReplicaPosterior(obs([0, 2, 2, 2]), n_data=3, likelihood='gaussian_vector')
    x = obs([100, 3, -1, 2])
    assert p.quantiles(x, [0, .1, .5, .9, 1]) == {0:-1,.1:-1,.5:2,.9:3,1:3}
    assert p.covariance(x,x) == pytest.approx(p.summarize(x)['posterior_std']**2)
    with pytest.raises(ValueError):
        p.quantiles(x, [-.1])


@pytest.mark.parametrize('ndata', [0,-1,1.5,True])
def test_bad_n_data(ndata):
    with pytest.raises(ValueError):
        ReplicaPosterior(obs([1,2,3]),n_data=ndata,likelihood='nnpdf_chi')


@pytest.mark.parametrize('method', ['', 'automatic', None])
def test_bad_likelihood(method):
    with pytest.raises(ValueError):
        ReplicaPosterior(obs([1,2,3]),n_data=1,likelihood=method)


@pytest.mark.parametrize('values', [[-1,2,3],[1,-2,3]])
def test_negative_chi2(values):
    with pytest.raises(ValueError):
        ReplicaPosterior(obs(values),n_data=1,likelihood='gaussian_vector')


@pytest.mark.parametrize('error_type', ['hessian','symmhessian'])
def test_not_replica_prior(error_type):
    with pytest.raises(ValueError):
        ReplicaPosterior(obs([1,2,3],error_type=error_type),n_data=1,likelihood='gaussian_vector')


def test_no_cross_set_pairing():
    p = ReplicaPosterior(obs([1,2,3]),n_data=1,likelihood='gaussian_vector')
    x = obs([1,2,3],identity='prior:B')
    for fn in (p.summarize, p.quantiles, lambda v: p.covariance(v, v)):
        with pytest.raises(ValueError):
            fn(x)


def test_gaussian_conjugate_limit():
    from scipy.special import ndtri
    n = 10000
    x = ndtri((np.arange(n)+.5)/n)
    # N(0,1) prior and y=1.5 with independent Gaussian sigma=.5.
    chi = ((x-1.5)/.5)**2
    p = ReplicaPosterior(obs([9, *chi]), n_data=1, likelihood='gaussian_vector')
    s = p.summarize(obs([0, *x]))
    assert s['posterior_mean'] == pytest.approx(1.2, abs=1e-4)
    assert s['posterior_std'] == pytest.approx(math.sqrt(.2), abs=1e-4)


def _comparison_with_subset():
    from physics_agent.tools.dataset_comparison import ExperimentalData, MemberPredictions, compare_dataset

    ids = (8, 2, 11)
    data = ExperimentalData("fixture:v1", ids, [0., 0., 0.], ids, [[1, .3, 0], [.3, 1, 0], [0, 0, 1]],
                            "fixed experimental covariance")
    ensemble = Ensemble("fixture:replicas", 4, "replicas")
    prediction = MemberPredictions(data.identity, ensemble, ids, (0, 1, 2, 3),
                                   [[1., 1., 2., 3.], [2., 2., 2., 1.], [1., 1., 3., 1.]])
    return compare_dataset(data, prediction, groups={"subset": (11, 8)}), ensemble


@pytest.mark.parametrize("group,n_data", [("all", 3), ("subset", 2)])
def test_dataset_comparison_binding_and_json(group, n_data):
    result, ensemble = _comparison_with_subset()
    chi2 = MemberValues(ensemble, result["groups"][group]["chi2_members"])
    reference = ReplicaPosterior(chi2, n_data=n_data, likelihood="nnpdf_chi")
    from_result = ReplicaPosterior.from_dataset_comparison(result, group=group, likelihood="nnpdf_chi")
    archived = ReplicaPosterior.from_dataset_comparison(json.loads(json.dumps(result)),
                                                       group=group, likelihood="nnpdf_chi")
    assert from_result == archived == reference


def test_dataset_comparison_rejects_bad_axes_and_group():
    result, _ = _comparison_with_subset()
    with pytest.raises(ValueError, match="unknown comparison group"):
        ReplicaPosterior.from_dataset_comparison(result, group="absent", likelihood="gaussian_vector")
    result["groups"]["subset"]["npoints"] = 3
    with pytest.raises(ValueError, match="point count"):
        ReplicaPosterior.from_dataset_comparison(result, group="subset", likelihood="gaussian_vector")
    result["groups"]["all"]["chi2_members"]["0"] = 0.0
    with pytest.raises(ValueError, match="duplicate"):
        ReplicaPosterior.from_dataset_comparison(result, likelihood="gaussian_vector")
    result["member_ids"].reverse()
    with pytest.raises(ValueError, match="member axis"):
        ReplicaPosterior.from_dataset_comparison(result, likelihood="gaussian_vector")
