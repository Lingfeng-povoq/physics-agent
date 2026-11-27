"""Publication-table checks for a local CommonData conversion."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral
from pathlib import Path

from physics_agent.state.records import sha256


def require_source(path, expected_sha256):
    """Verify the exact bytes consumed by a conversion."""
    path = Path(path).resolve(strict=True)
    actual = sha256(path)
    if actual != expected_sha256:
        raise ValueError(f"Publication SHA-256 mismatch for {path}: {actual}")
    return path


def require_point_axis(actual, expected, label):
    """Require explicit, unique, nonnegative original IDs in the stated order."""
    actual, expected = tuple(actual), tuple(expected)
    for axis in (actual, expected):
        if (not axis or any(isinstance(i, bool) or not isinstance(i, Integral) or i < 0 for i in axis)
                or len(set(axis)) != len(axis)):
            raise ValueError(f"{label} requires unique nonnegative integer IDs")
    if actual != expected:
        raise ValueError(f"{label} differs from the expected original point axis")


@dataclass(frozen=True)
class ErrorColumn:
    """Map one signed published column to a CommonData uncertainty source."""

    source: str
    key: str
    treatment: str
    correlation_type: str
    representation: str

    def __post_init__(self):
        if (not self.source or not self.key or not self.correlation_type
                or self.treatment not in {"ADD", "MULT"}
                or self.representation not in {"percent", "absolute"}):
            raise ValueError(f"Invalid uncertainty specification: {self}")

    def absolute(self, central, value):
        if not isfinite(central) or not isfinite(value):
            raise ValueError(f"Nonfinite central value or uncertainty in {self.source}")
        if self.correlation_type == "UNCORR" and value < 0:
            raise ValueError(f"Negative uncorrelated uncertainty in {self.source}")
        if self.representation == "percent":
            if central <= 0:
                raise ValueError("Percent uncertainties require a positive central value")
            return central * value / 100
        return value


def validate_error_columns(header, value_columns, errors, excluded_columns):
    """Require a deliberate role for every unique published column."""
    header = tuple(header)
    roles = (*value_columns, *(error.source for error in errors), *excluded_columns)
    keys = tuple(error.key for error in errors)
    if len(set(roles)) != len(roles) or len(set(keys)) != len(keys):
        raise ValueError("Overlapping input columns or duplicate output uncertainty keys")
    if len(set(header)) != len(header) or set(header) != set(roles):
        raise ValueError("Published columns do not match the declared column mapping")


def require_native_files(observed, expected):
    """Check both paths and bytes of all files that a native loader resolved."""
    expected = {Path(path).resolve(strict=True) for path in expected}
    paths = [Path(item["path"]) for item in observed]
    if len(paths) != len(expected) or set(paths) != expected:
        raise ValueError("Native loader resolved unexpected CommonData files")
    for item in observed:
        require_source(item["path"], item["sha256"])
