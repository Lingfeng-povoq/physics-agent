from pathlib import Path
import runpy

import numpy as np
import pytest


def test_photon_row_receives_full_flavor_input_before_x_weighting():
    verify = Path(__file__).resolve().parents[1] / "examples/qed-fitting/verify.py"
    contract = runpy.run_path(str(verify))["contract_photon"]
    x = np.array([.1,.8])
    density = np.array([[4.,6.],[-1.,3.]])
    row = np.array([[2.,0.,1.,3.],[0.,2.,-3.,1.]])
    np.testing.assert_allclose(contract(x,row,density),[1.6,14.4])
    with pytest.raises(ValueError,match="full flavor/x"):
        contract(x,row,density[:1])
