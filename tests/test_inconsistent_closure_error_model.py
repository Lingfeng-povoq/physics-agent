import importlib.util
from pathlib import Path

import numpy as np
import pytest
import yaml


def example_module():
    path = Path(__file__).resolve().parents[1] / "examples/inconsistent-closure/error_model.py"
    spec = importlib.util.spec_from_file_location("inconsistent_error_model_example",path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_scale_only_selected_signed_shared_mode(tmp_path):
    model=example_module()
    data=tmp_path/"data.yml"
    data.write_text("data_central: [10.0]\n")
    errors=tmp_path/"errors.yml"
    definitions={
        "stat":{"type":"UNCORR","treatment":"ADD"},
        "shared_mult":{"type":"HC_calibration","treatment":"MULT"},
        "shared_add":{"type":"HC_add","treatment":"ADD"},
        "unc_mult":{"type":"UNCORR","treatment":"MULT"},
    }
    selector=dict(inconsistent_datasets=["plus"],treatment_names=["MULT"],names_uncertainties=["CORR","SPECIAL"])
    parts=[]
    for kind,signed in (("minus",-2.),("plus",3.)):
        errors.write_text(yaml.safe_dump({"definitions":definitions,
             "bins":[{"stat":1.,"shared_mult":signed,"shared_add":2.,"unc_mult":.2}]},sort_keys=False))
        parts.append(model.components(data,errors,np.array([0]),np.array([10.]),kind,selector))
    assert parts[0][5] == []
    assert parts[1][5] == [("shared_mult","HC_calibration")]
    original,_,_=model.joint(parts,1.)
    changed,_,_=model.joint(parts,.5)
    assert changed[0,0] == original[0,0]
    assert changed[0,1] == pytest.approx(1.)
    assert changed[1,1] == pytest.approx(original[1,1]-6.75)
    np.linalg.cholesky(changed)


def test_export_matches_source_identity_through_yaml_order(tmp_path):
    model=example_module()
    raw={
        "stat":{"type":"UNCORR","treatment":"ADD"},
        "mult":{"type":"HC_1","treatment":"MULT"},
        "add":{"type":"HC_2","treatment":"ADD"},
    }
    values={"stat":np.array([1.]),"mult":np.array([-2.]),"add":np.array([3.])}
    source=(np.array([10.]),raw,values,np.array([1.]),{},[("mult","HC_1")])
    exported={"definitions":{"stat":raw["stat"],"sys_1":raw["mult"],"sys_2":raw["add"]},
              "bins":[{"stat":1.,"sys_1":-2.,"sys_2":3.}]}
    path=tmp_path/"exported.yml"
    path.write_text(yaml.safe_dump(exported,sort_keys=True))
    model.check_export(source,path,np.array([0]),np.array([20.]),.5)
    exported["bins"][0]["sys_1"] = -4.
    path.write_text(yaml.safe_dump(exported,sort_keys=True))
    with pytest.raises(AssertionError):
        model.check_export(source,path,np.array([0]),np.array([20.]),.5)
