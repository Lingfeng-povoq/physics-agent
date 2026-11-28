from pathlib import Path
import runpy

import numpy as np
import pytest


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/future-test/verify.py"


def test_replica_covariance_keeps_full_sample_structure():
    functions = runpy.run_path(str(EXAMPLE))
    cov = functions["covariance_from_replicas"](np.array([[1.0, 2.0, 3.0], [6.0, 4.0, 2.0]]))
    np.testing.assert_allclose(cov, [[1.0, -2.0], [-2.0, 4.0]])
    assert functions["spectrum"](cov)["rank"] == 1
    calc = functions["quadratic"](cov + np.eye(2), np.array([[1.0], [0.0]]))
    assert calc[0] == pytest.approx(5.0 / 6.0)


def test_experimental_covariance_preserves_signed_modes_and_uncorrelated_scales():
    functions = runpy.run_path(str(EXAMPLE))
    errors = {
        "definitions": {"stat": {"treatment": "ADD", "type": "UNCORR"},
                        "mode": {"treatment": "MULT", "type": "HC_shared"}},
        "bins": [{"stat": 2., "mode": 1.}, {"stat": 1., "mode": -3.}],
    }
    cov = functions["experiment_covariance"](errors, [1, 0])
    np.testing.assert_allclose(cov, [[10., -3.], [-3., 5.]])
