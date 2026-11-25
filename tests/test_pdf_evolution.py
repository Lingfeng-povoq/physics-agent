import math
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("eko")
from eko.io.runcards import OperatorCard, TheoryCard
from ekobox.cards import example

from physics_agent.tools.pdf_derived import Ensemble
from physics_agent.tools.pdf_evolution import prepare_operator
from physics_agent.tools.pdf_evolution_results import BoundaryEnsemble, active_pids, apply_operator
from physics_agent.tools.pdf_moments import Moment


def cards():
    theory = example.theory().raw
    theory["heavy"]["matching_ratios"] = [0, math.inf, math.inf]
    theory["couplings"]["ref"] = [2., 4]
    op = example.operator().raw
    op.update(init=[2.,4], mugrid=[[2.,4]], xgrid=[.01,.05,.1,.2,.4,.6,.8,1.])
    op["configs"].update(interpolation_polynomial_degree=2, n_integration_cores=1)
    return TheoryCard.from_dict(theory), OperatorCard.from_dict(op)


def source():
    return BoundaryEnsemble(
        Ensemble("fixture:xf-boundary", 3, "replicas"),2.,4,(.01,1.),active_pids(4),
        lambda m,p,x: (m+1)*x*(1-x) if p==21 else 0., {"source":"analytic fixture"},
    )


def test_native_same_scale_linearity_scaling_and_reuse(tmp_path):
    theory, operator = cards()
    first = prepare_operator(theory,operator,tmp_path)
    second = prepare_operator(theory,operator,tmp_path)
    assert not first.reused and second.reused and first.identity==second.identity
    evolved = apply_operator(second,source())
    point = evolved.at(2.,4).point({21:1},.4)
    assert point.members.values == pytest.approx([.24,.48,.72])
    assert evolved.at(2.,4).point({21:1},.4,convention="f").members.values == pytest.approx([.6,1.2,1.8])
    assert point.members.ensemble.identity != source().ensemble.identity
    assert point.members.ensemble.error_type=="replicas"
    hessian = replace(source(), ensemble=Ensemble("fixture:hessian", 3, "symmhessian", 90))
    hessian_result = apply_operator(second, hessian)
    assert hessian_result.ensemble.error_type == "symmhessian"
    assert hessian_result.ensemble.native_confidence_level == 90
    changed = replace(source(),evaluate_xf=lambda m,p,x: (m+2)*x*(1-x) if p==21 else 0.)
    assert apply_operator(second,changed).ensemble != evolved.ensemble
    with pytest.raises(ValueError,match="exact"):
        evolved.at(2.,3)
    with pytest.raises(ValueError,match="outside"):
        evolved.at(2.,4).point({21:1},.005)
    with pytest.raises(ValueError,match="active"):
        evolved.at(2.,4).point({5:1},.4)
    with pytest.raises(ValueError,match="outside"):
        evolved.at(2.,4).moment(Moment({21:1},2,2,.005,1.))


def test_invalid_metadata_and_operator_mismatch(tmp_path):
    theory,op=cards()
    artifact=prepare_operator(theory,op,tmp_path)
    with pytest.raises(ValueError,match="Boundary Q"):
        apply_operator(artifact,replace(source(),Q_GeV=2.1))
    with pytest.raises(ValueError,match="outside"):
        apply_operator(artifact,replace(source(),x_range=(.05,1.)))
    grid=replace(source(),pids=(*active_pids(4),5),evaluate_xf=lambda m,p,x: .1)
    with pytest.raises(ValueError,match="inactive"):
        apply_operator(artifact,grid)
    op.mugrid=[(2.,5)]
    with pytest.raises(ValueError,match="inconsistent"):
        prepare_operator(theory,op,tmp_path)


def test_changed_cards_have_new_identity_and_damaged_archive_fails(tmp_path):
    theory,op = cards()
    old = prepare_operator(theory,op,tmp_path)
    op.configs.ev_op_iterations += 1
    changed = prepare_operator(theory,op,tmp_path)
    assert changed.identity != old.identity and not changed.reused
    with changed.path.open("ab") as file:
        file.write(b"damage for test")
    with pytest.raises(ValueError,match="checksum"):
        apply_operator(changed,source())
    with pytest.raises(ValueError,match="cache"):
        prepare_operator(theory,op,tmp_path)
