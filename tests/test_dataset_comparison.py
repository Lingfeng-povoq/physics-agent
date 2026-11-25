import json

import numpy as np
import pytest

from physics_agent.tools.dataset_comparison import ExperimentalData, MemberPredictions, compare_dataset
from physics_agent.tools.pdf_derived import Ensemble


def data(cov=((4., 1.), (1., 2.)), cids=(10, 20), ids=(10, 20), values=(1., 2.)):
    return ExperimentalData('data:A', ids, values, cids, cov, 'fixed experimental')


def pred(values=((2., 3., 1.), (4., 1., 5.)), ids=(10, 20), mids=(0, 1, 2),
         e=None, identity='data:A'):
    return MemberPredictions(identity, e or Ensemble('PDF:A', 3, 'replicas'), ids, mids, values)


def test_full_and_subsets():
    d, p = data(), pred()
    out = compare_dataset(d, p, groups={'one': [10], 'two': [20]})
    r = p.values - d.values[:, None]
    expected = np.einsum('ik,ij,jk->k', r, np.linalg.inv(d.covariance), r)
    a = out['groups']['all']
    assert list(a['chi2_members'].values()) == pytest.approx(expected)
    assert a['chi2_member0'] == pytest.approx(expected[0])
    assert a['chi2_member_summary']['central'] == pytest.approx(expected[1:].mean())
    assert a['chi2_member_summary']['error'] == pytest.approx(expected[1:].std(ddof=0))
    assert a['chi2_at_replica_mean_prediction'] == pytest.approx(r[:, 1:].mean(1) @ np.linalg.solve(d.covariance, r[:, 1:].mean(1)))
    assert out['groups']['one']['chi2_member0'] == pytest.approx(.25)
    assert out['groups']['two']['chi2_member0'] == pytest.approx(2.)
    assert a['chi2_member0'] != pytest.approx(2.25)
    assert out['prediction_summaries'][0]['member0'] == 2
    json.dumps(out, allow_nan=False)


def test_axis_permutations():
    d, p = data(), pred()
    d2 = data(cov=d.covariance[::-1, ::-1], cids=(20,10))
    p2 = pred(values=p.values[[1,0]][:,[2,0,1]], ids=(20,10), mids=(2,0,1))
    assert compare_dataset(d, p) == compare_dataset(d2, p2)


@pytest.mark.parametrize('cov', [[[1,2],[2,1]], [[1,1],[1,1]], [[0,0],[0,1]],
                                [[1,.1],[.2,1]], [[1,float('nan')],[0,1]], [[1,0],[0,float('inf')]]])
def test_bad_covariance(cov):
    with pytest.raises(ValueError):
        data(cov=cov)


@pytest.mark.parametrize('kwargs', [dict(cids=(10,30)), dict(cids=(10,10)), dict(ids=(10,10)),
                                    dict(values=(1,float('nan'))), dict(values=(1,)),
                                    dict(cov=[[1,0,0],[0,1,0],[0,0,1]])])
def test_bad_data_axes(kwargs):
    with pytest.raises(ValueError):
        data(**kwargs)


@pytest.mark.parametrize('kwargs', [dict(mids=(0,1,1)),dict(mids=(0,1,3)),dict(mids=(0,1)),
                                    dict(mids=('0',1,2)),dict(ids=(10,10)),
                                    dict(values=[[1,2],[3,4]]), dict(values=[[1,2,3],[4,5,float('nan')]])])
def test_bad_prediction_axes(kwargs):
    with pytest.raises(ValueError):
        pred(**kwargs)


@pytest.mark.parametrize('p', [pred(identity='data:B'), pred(ids=(10,30))])
def test_mismatch(p):
    with pytest.raises(ValueError):
        compare_dataset(data(),p)


@pytest.mark.parametrize('groups', [{'all':[10]}, {'bad':[30]}, {'empty':[]}, {'dup':[10,10]}])
def test_bad_groups(groups):
    with pytest.raises(ValueError):
        compare_dataset(data(),pred(),groups=groups)


@pytest.mark.parametrize('error_type,expected', [('symmhessian', np.sqrt(5)), ('hessian', .5)])
def test_hessian(error_type,expected):
    e = Ensemble('PDF:H',3,error_type,68.26894921370858)
    p = pred(values=((1.,2.,3.),(2.,2.,2.)),e=e)
    out = compare_dataset(data(),p)
    assert out['prediction_summaries'][0]['error'] == pytest.approx(expected)
    assert out['groups']['all']['chi2_at_replica_mean_prediction'] is None
    assert out['groups']['all']['chi2_member_summary']['central'] == 0


def test_no_silent_input_mutation():
    c=np.eye(2)
    d=data(cov=c)
    c[0,0]=5
    assert d.covariance[0,0]==1
    with pytest.raises(ValueError):
        d.covariance[0,0]=3


def test_ddof_is_explicit():
    d,p=data(),pred()
    a=compare_dataset(d,p,replica_ddof=0)['groups']['all']['chi2_member_summary']
    b=compare_dataset(d,p,replica_ddof=1)['groups']['all']['chi2_member_summary']
    assert b['error']==pytest.approx(a['error']*np.sqrt(2))
