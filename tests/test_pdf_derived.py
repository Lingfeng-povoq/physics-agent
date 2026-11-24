import math
import pytest

from physics_agent.tools.pdf_derived import (
    Ensemble, MemberValues, linear_combination, ratio,
    replica_quantiles, replica_covariance, replica_correlation,
)


def ensemble():
    return Ensemble("synthetic:release-v1", 4, "replicas")


def members(values, e=None):
    return MemberValues(e or ensemble(), dict(enumerate(values)))


def test_member_ids_sorted_not_insertion_order():
    obs = MemberValues(ensemble(), {2: 4, 0: 90, 3: 6, 1: 2})
    assert obs.values == (90, 2, 4, 6)
    assert obs.summary()["central"] == 4
    assert obs.summary()["member0"] == 90
    assert obs.summary()["error"] == 2
    assert obs.summary(replica_ddof=0)["error"] == pytest.approx(math.sqrt(8/3))


@pytest.mark.parametrize("data", [
    {0: 1, 1: 2, 2: 3}, {0: 1, 1: 2, 2: 3, 4: 4},
    {0: 1, 1: 2, 2: 3, 3: float('nan')},
    {0: 1, 1: 2, 2: 3, 3: float('inf')},
    {0: 1, True: 2, 2: 3, 3: 4}, {0: 1, 1: 2, 2: 3, 3: '4'},
])
def test_bad_member_data_rejected(data):
    with pytest.raises(ValueError):
        MemberValues(ensemble(), data)


def test_unlabelled_sequences_rejected():
    with pytest.raises(TypeError):
        MemberValues(ensemble(), [0, 1, 2, 3])


@pytest.mark.parametrize("args", [
    ('', 4, 'replicas'), ('set', 2, 'replicas'), ('set', 4, 'custom'),
    ('set', 4, 'hessian', 90), ('set', 3, 'hessian'),
    ('set', 3, 'symmhessian', 100), ('set', 3, 'replicas', 68),
])
def test_invalid_ensemble(args):
    with pytest.raises(ValueError):
        Ensemble(*args)


def test_immutable_member_values():
    data = {0: 1, 1: 2, 2: 3, 3: 4}
    obs = MemberValues(ensemble(), data)
    data[0] = 99
    obs.as_dict()[0] = 101
    assert obs.values[0] == 1


def test_linear_combination_preserves_covariance_and_sign():
    a, b = members([2, 1, 2, 3]), members([5, 6, 5, 4])
    total = linear_combination([(1, a), (1, b)])
    assert total.values == (7, 7, 7, 7)
    assert total.summary()["error"] == 0
    assert linear_combination([(1, a), (-1, b)]).values == (-3, -5, -3, -1)
    assert replica_covariance(a, b) == -1
    assert replica_covariance(a, b, ddof=0) == pytest.approx(-2/3)
    assert replica_correlation(a, b) == -1
    assert replica_correlation(a, total) is None


def test_cross_set_pairing_rejected_for_all_operations():
    a = members([1, 2, 3, 4])
    b = members([1, 2, 3, 4], Ensemble('different-release', 4, 'replicas'))
    for operation in (ratio, replica_covariance, replica_correlation):
        with pytest.raises(ValueError, match='different ensembles'):
            operation(a, b)
    with pytest.raises(ValueError, match='different ensembles'):
        linear_combination([(1, a), (1, b)])


def test_ratio_before_summary_not_ratio_of_means():
    a, b = members([7, 2, 8, 18]), members([2, 1, 2, 3])
    result = ratio(a, b)
    assert result.complete
    obs = result.as_observable()
    assert obs.values == (3.5, 2, 4, 6)
    assert obs.summary()['central'] == 4
    assert a.summary()['central']/b.summary()['central'] != 4
    assert replica_quantiles(obs) == pytest.approx({.16: 2.64, .5: 4, .84: 5.36})


def test_signed_and_near_zero_ratios_retained():
    a, b = members([1, 1, 1, 1]), members([2, -1, 1e-9, -1e-10])
    r = ratio(a, b, denominator_atol=1e-8)
    assert r.complete and r.denominator_has_both_signs
    assert r.negative_denominator_members == (1, 3)
    assert r.near_zero_denominator_members == (2, 3)
    assert r.zero_denominator_members == ()
    assert r.as_observable().values == pytest.approx((.5, -1, 1e9, -1e10))
    assert ratio(a, b).near_zero_denominator_members == ()


def test_relative_threshold_uses_declared_scale():
    a, b = members([1, 1, 1, 1]), members([10, -.009, .011, 1])
    r = ratio(a, b, denominator_rtol=.001)
    assert r.denominator_scale == 10
    assert r.denominator_threshold == .01
    assert r.near_zero_denominator_members == (1,)
    assert r.min_abs_denominator == .009
    assert r.min_abs_denominator_members == (1,)


def test_zero_member0_and_replica_block_summary():
    a, b = members([1, 1, 1, 1]), members([0, 1, -0., -1])
    r = ratio(a, b)
    assert not r.complete
    assert r.zero_denominator_members == (0, 2)
    assert r.min_abs_denominator_members == (0, 2)
    assert r.as_dict() == {0: None, 1: 1, 2: None, 3: -1}
    with pytest.raises(ValueError, match='no complete ensemble summary'):
        r.as_observable()


def test_overflow_is_not_dropped():
    r = ratio(members([1, 1e308, 1, 1]), members([1, 1e-308, 1, 1]))
    assert not r.complete and r.nonfinite_quotient_members == (1,)
    assert r.values[1] is None


@pytest.mark.parametrize('kwargs', [dict(denominator_atol=-1), dict(denominator_rtol=float('inf'))])
def test_invalid_denominator_threshold(kwargs):
    a = members([1, 2, 3, 4])
    with pytest.raises(ValueError):
        ratio(a, a, **kwargs)


@pytest.mark.parametrize('error_type,values,err', [
    ('symmhessian', [1, 3, 2], math.sqrt(5)),
    ('hessian', [1, 3, 0], 1.5),
])
def test_hessian_reuses_existing_summary(error_type, values, err):
    e = Ensemble('synthetic-hessian', 3, error_type, 68.26894921370858)
    a, b = members(values, e), members([1, 1, 1], e)
    derived = ratio(a, b).as_observable()
    assert derived.summary()['central'] == 1
    assert derived.summary()['error'] == pytest.approx(err)
    for op in (replica_quantiles, lambda x: replica_covariance(x, x)):
        with pytest.raises(ValueError, match='only for unweighted replicas'):
            op(derived)


def test_quantile_endpoints_exclude_member0():
    obs = members([10000, -2, 1, 4])
    assert replica_quantiles(obs, [0, 1]) == {0: -2, 1: 4}
    with pytest.raises(ValueError):
        replica_quantiles(obs, [1.1])


def test_empty_linear_combination_and_bad_coefficient():
    with pytest.raises(ValueError):
        linear_combination([])
    with pytest.raises(ValueError):
        linear_combination([(float('nan'), members([0, 1, 2, 3]))])
