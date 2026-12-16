from dataclasses import replace
import json

import numpy as np
import pytest

from physics_agent.tools.dataset_comparison import ExperimentalData, MemberPredictions
from physics_agent.tools.pdf_derived import Ensemble
from physics_agent.tools.replica_replay import PredictionBlock, combine_independent_blocks, score_block


P = {4: "jet", 7: "W"}
E = Ensemble("sample", 3, "replicas")


def pair(name="A", rho=0.5):
    data = ExperimentalData(name, (4, 7), [1, 2], (4, 7), [[1, rho], [rho, 1]], "exp")
    pred = PredictionBlock(name, E, (4, 7), (1, 2), [[1, 3], [2, 4]], [2, 3])
    return data, pred


def test_correlated_partition_and_distinct_centres():
    data, pred = pair()
    with pytest.raises(ValueError, match="Complete ensemble"):
        MemberPredictions("A", E, pred.point_ids, pred.member_ids, pred.values)
    result = score_block(data, pred, P)
    assert result["chi2"] == pytest.approx(4 / 3)
    assert result["zero_cross_process_chi2"] == pytest.approx(2)
    assert result["delta_chi2"] == pytest.approx(-2 / 3)
    assert result["chi2_member0"] is None
    other = score_block(data, replace(pred, member0=[1, 2]), P)
    assert other["chi2_member0"] == 0 and other["chi2"] == result["chi2"]
    merged = combine_independent_blocks([result, score_block(*pair("B", -0.5), P)])
    assert merged["n"] == 4
    assert merged["member0_per_point"] is None
    assert merged["per_point"] == pytest.approx(4 / 3)
    assert merged["q_at_float64_mean"] == pytest.approx(4 / 3)
    assert merged["mean_member_q"] == pytest.approx(8 / 3)
    assert merged["leave_one_out_range"] == pytest.approx([0, 16 / 3])
    assert merged["process_weighted"] == merged["zero_cross_process"] == 1
    json.dumps(merged, allow_nan=False)
    with pytest.raises(ValueError, match="distinct"):
        combine_independent_blocks([result, result])
    with pytest.raises(ValueError, match="covariance"):
        combine_independent_blocks([result, dict(result, identity="B", covariance="t0")])


def test_permutations_and_column_receipts():
    d, p = pair()
    d = replace(d, values=[1, 4], covariance=[[1.0, 0.4], [0.4, 3.0]])
    a = score_block(d, p, P)
    pred = replace(p, point_ids=(7, 4), values=p.values[::-1], native_mean=p.native_mean[::-1])
    d2 = replace(d, point_ids=(7, 4), values=d.values[::-1], covariance_ids=(7, 4),
                 covariance=d.covariance[::-1, ::-1])
    assert score_block(d2, pred, P)["chi2"] == pytest.approx(a["chi2"])
    with pytest.raises(ValueError, match="expected 4, got 7"):
        score_block(d, pred, P)
    swapped = replace(p, values=p.values[:, ::-1])
    assert score_block(d, swapped, P)["chi2"] == a["chi2"]
    p.verify_columns(p.column_hashes())
    with pytest.raises(ValueError, match="A: changed prediction column for member 1"):
        swapped.verify_columns(p.column_hashes())
    with pytest.raises(ValueError, match="partition"):
        score_block(d, p, {4: "jet"})


@pytest.mark.parametrize("change", [
    {"member_ids": (2, 1)}, {"member_ids": (0, 1)}, {"member_ids": (True, 2)},
    {"values": [[1, 3], [2, np.nan]]}, {"native_mean": [1, 2]}, {"member0": [0]},
    {"ensemble": Ensemble("wrong", 3, "hessian", 90)},
])
def test_invalid_inputs(change):
    with pytest.raises(ValueError):
        replace(pair()[1], **change)


def test_stored_precision_is_not_silently_replaced():
    d, p = pair()
    stored = replace(p, native_mean=np.array([2.0000002, 3], dtype="f4"))
    result = score_block(d, stored, P)
    assert result["chi2"] != result["chi2_at_float64_mean"]
    assert result["chi2_at_float64_mean"] == pytest.approx(4 / 3)
