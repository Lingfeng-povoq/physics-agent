from hashlib import sha256

import pytest

from physics_agent.tools.commondata_ingestion import (
    ErrorColumn,
    require_native_files,
    require_point_axis,
    require_source,
    validate_error_columns,
)


def test_original_axis_requires_identity_and_order():
    require_point_axis([4, 8, 9], (4, 8, 9), "cuts")
    for supplied in ([8, 4, 9], [4, 8, 10], [4, 8, 8], [4, 8, True], [4, 8, -1]):
        with pytest.raises(ValueError, match="cuts"):
            require_point_axis(supplied, [4, 8, 9], "cuts")


def test_error_mapping_accounts_for_all_columns_and_signs():
    unc = ErrorColumn("stat", "stat", "ADD", "UNCORR", "percent")
    corr = ErrorColumn("scale", "signed", "MULT", "EXPERIMENT_scale", "percent")
    validate_error_columns(["central", "stat", "scale", "total"], ["central"], [unc, corr], ["total"])
    assert corr.absolute(4, -2.5) == -0.1
    assert unc.absolute(4, 2.5) == 0.1
    with pytest.raises(ValueError, match="Negative uncorrelated"):
        unc.absolute(4, -2.5)
    with pytest.raises(ValueError, match="Nonfinite"):
        corr.absolute(4, float("nan"))
    with pytest.raises(ValueError, match="Published columns"):
        validate_error_columns(["central", "stat", "scale", "other"], ["central"], [unc, corr], ["total"])
    with pytest.raises(ValueError, match="Overlapping"):
        validate_error_columns(["central", "stat", "scale"], ["central", "stat"], [unc, corr], [])


def test_native_files_require_exact_paths_and_hashes(tmp_path):
    expected = tmp_path / "overlay.yaml"
    installed = tmp_path / "installed.yaml"
    for path in (expected, installed):
        path.write_bytes(b"identical bytes\n")
    digest = sha256(expected.read_bytes()).hexdigest()
    assert require_source(expected, digest) == expected
    require_native_files([{"path": str(expected), "sha256": digest}], [expected])
    with pytest.raises(ValueError, match="unexpected CommonData files"):
        require_native_files([{"path": str(installed), "sha256": digest}], [expected])
    with pytest.raises(ValueError, match="unexpected CommonData files"):
        require_native_files([{"path": str(expected), "sha256": digest}] * 2, [expected])
    expected.write_bytes(b"changed\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        require_native_files([{"path": str(expected), "sha256": digest}], [expected])
