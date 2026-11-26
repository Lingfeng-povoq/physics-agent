import json

import numpy as np
import pandas as pd
import pytest

from physics_agent.tools.dataset_comparison import ExperimentalData, MemberPredictions, compare_dataset
from physics_agent.tools.nnpdf_comparison import _BoundDataset
from physics_agent.tools.nnpdf_joint_comparison import (
    ErrorExclusion,
    ExperimentalErrorPolicy,
    JointPoint,
    _error_view,
    _joint_covariance,
)
from physics_agent.tools.pdf_derived import Ensemble


def commondata(name, entries, y, stat, sources):
    native = pytest.importorskip("nnpdf_data.coredata")
    index = pd.Index(entries)
    data = pd.DataFrame({"process": "DIS", "kin1": 0., "kin2": 0., "kin3": 0.,
                         "data": np.asarray(y, dtype=float), "stat": np.asarray(stat, dtype=float)}, index=index)
    errors = pd.DataFrame(np.asarray([v for _, _, v in sources], dtype=float).T, index=index,
                          columns=[t for _, t, _ in sources])
    types = pd.DataFrame([(kind, treatment) for kind, treatment, _ in sources],
                         columns=["name", "treatment"], index=range(1, len(sources) + 1))
    return native.CommonData(name, len(index), "DIS", 3, len(types),
                             pd.concat([data, errors], axis=1), types)


def bound(cd):
    return _BoundDataset(None, None, cd, pd.DataFrame(),
                         {"cuts": {"selected_ids": [i - 1 for i in cd.central_values.index]}})


def test_native_shared_and_local_errors_in_both_covariance_modes():
    pytest.importorskip("validphys.covmats")
    a = commondata("A", [3, 1], [10, 20], [1, 1],
                   [("CORR", "ADD", [2, -1]), ("UNCORR", "ADD", [.3, .4]), ("S", "MULT", [5, 10])])
    b = commondata("B", [1, 4], [4, 5], [.5, .6],
                   [("CORR", "ADD", [3, 4]), ("UNCORR", "ADD", [.2, .1]), ("S", "ADD", [1, -2])])
    policy = ExperimentalErrorPolicy("Fixture assigns S scope across datasets", ("S",))
    views = [_error_view(cd, policy)[0] for cd in (a, b)]
    blocks = np.zeros((4, 4))
    blocks[:2, :2] = np.diag([1 + .3**2, 1 + .4**2]) + np.outer([2, -1], [2, -1])
    blocks[2:, 2:] = np.diag([.5**2 + .2**2, .6**2 + .1**2]) + np.outer([3, 4], [3, 4])
    for refs, shared in [(None, [.5, 2, 1, -2]),
                         ([np.array([8, 12]), np.array([6, 7])], [.4, 1.2, 1, -2])]:
        actual, provider, vectors = _joint_covariance([bound(a), bound(b)], views, refs)
        np.testing.assert_allclose(actual, blocks + np.outer(shared, shared), atol=1e-15)
        assert list(vectors) == ["S"]
        np.testing.assert_allclose(vectors["S"], shared, atol=1e-15)
        assert ("_t0_" in provider) == (refs is not None)


def test_singleton_joint_provider_reduces_to_existing_native_provider():
    covmats = pytest.importorskip("validphys.covmats")
    cd = commondata("A", [2, 1], [1, 2], [.15, .2],
                    [("S", "MULT", [3, 4]), ("CORR", "ADD", [.14, -.25])])
    view, _ = _error_view(cd, ExperimentalErrorPolicy("Published experimental S", ("S",)))
    refs = np.array([1.2, 2.3])
    actual, _, vectors = _joint_covariance([bound(cd)], [view], [refs])
    old = covmats.t0_covmat_from_systematics(view, dataset_input=None, use_weights_in_covmat=False,
                                             dataset_t0_predictions=refs)
    np.testing.assert_allclose(actual, old, atol=1e-15, rtol=1e-15)
    assert vectors == {}


def test_policy_explicitly_classifies_and_filters_without_mutating_source():
    pytest.importorskip("validphys.covmats")
    cd = commondata("B", [1, 2], [1, 2], [.1, .2],
                    [("THEORYCORR", "ADD", [2, 3]), ("EXT0", "ADD", [4, 5]), ("S", "MULT", [6, 7])])
    with pytest.raises(ValueError, match="exclude theory"):
        _error_view(cd, ExperimentalErrorPolicy("No policy for theory sources"))
    exclusions = (ErrorExclusion("THEORYCORR", "theory covariance excluded"),
                  ErrorExclusion("EXT", "fixture-specific model source", prefix=True))
    with pytest.raises(ValueError, match="classify named systematic S"):
        _error_view(cd, ExperimentalErrorPolicy("Use only experiment", exclusions=exclusions))
    view, provenance = _error_view(cd, ExperimentalErrorPolicy("S is experimental", ("S",), exclusions))
    assert cd.systype_table["name"].tolist() == ["THEORYCORR", "EXT0", "S"]
    assert view.systematic_errors().columns.tolist() == ["S"]
    assert [source["type"] for source in provenance["systematics"] if not source["retained"]] == ["THEORYCORR", "EXT0"]
    with pytest.raises(ValueError, match="unmatched"):
        _error_view(cd, ExperimentalErrorPolicy("S is experimental", ("S", "typo"), exclusions))


def test_joint_point_identity_and_member_axes_are_independent():
    a, b = JointPoint("A", "legacy", 0).key(), JointPoint("B", "legacy", 0).key()
    assert a != b != JointPoint("B", None, 0).key()
    assert json.loads(a) == ["A", "legacy", 0]
    data = ExperimentalData("joint", [a, b], [1, 2], [b, a], [[2, 1], [1, 4]], "fixed t0")
    mc = MemberPredictions("joint", Ensemble("pdf:mc", 3, "replicas"), [b, a], [1, 0, 2],
                           [[2, 5, 3], [1, 2, 0]])
    hessian = MemberPredictions("joint", Ensemble("pdf:hessian", 5, "symmhessian", 68.26894921370858),
                                [a, b], [0, 1, 2, 3, 4], [[2, 3, 2, 1, 0], [2, 4, 3, 2, 1]])
    compared = [compare_dataset(data, p, groups={"A": [a]}) for p in (mc, hessian)]
    assert [r["member_ids"] for r in compared] == [list(range(3)), list(range(5))]
    assert [r["groups"]["A"]["chi2_member0"] for r in compared] == [.25, .25]
    assert compared[0]["groups"]["all"]["chi2_member0"] != compared[1]["groups"]["all"]["chi2_member0"]
    assert compared[1]["groups"]["all"]["chi2_at_replica_mean_prediction"] is None
    with pytest.raises(ValueError, match="unique"):
        ExperimentalData("joint", [a, a], [1, 2], [a, b], np.eye(2), "fixed t0")
    with pytest.raises(ValueError, match="do not match exactly"):
        compare_dataset(data, MemberPredictions("joint", mc.ensemble, [a, JointPoint("C", None, 0).key()],
                                                mc.member_ids, mc.values))
    with pytest.raises(ValueError, match="identities"):
        compare_dataset(data, MemberPredictions("other", mc.ensemble, [a, b], mc.member_ids, mc.values))


def test_non_positive_definite_native_matrix_fails_without_regularization():
    pytest.importorskip("validphys.covmats")
    cd = commondata("A", [1, 2], [1, 2], [0, 0], [("CORR", "ADD", [1, 1])])
    matrix, _, _ = _joint_covariance([bound(cd)], [cd], None)
    ids = [JointPoint("A", "legacy", i).key() for i in range(2)]
    with pytest.raises(ValueError, match="not positive definite"):
        ExperimentalData("joint", ids, [1, 2], ids, matrix, "experimental")
