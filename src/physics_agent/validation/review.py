"""Compare a sealed numerical opinion to a coordinator's frozen primary calculation."""

from math import isclose, isfinite


def validate_reference(reference):
    if isinstance(reference, dict) and reference:
        for key, value in reference.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("expected named evidence")
            validate_reference(value)
    elif type(reference) not in (int, float) or not isfinite(reference):
        raise ValueError("reference must be a nonempty tree of finite numbers")


def compare(reference, evidence):
    """Require exact coverage and counts. Use the frozen replay tolerances for floats."""
    validate_reference(reference)
    errors = []
    checked = 0

    def check(path, expected, found):
        nonlocal checked
        if isinstance(expected, dict):
            if isinstance(found, dict):
                for key in sorted(expected.keys() | found.keys()):
                    if key not in expected or key not in found:
                        errors.append(
                            {"path": [*path, key], "error": "unexpected" if key in found else "missing"}
                        )
                    else:
                        check([*path, key], expected[key], found[key])
            else:
                errors.append({"path": path, "error": "expected named measurements"})
            return
        checked += 1
        if type(expected) is int:
            ok = type(found) is int and found == expected
        else:
            ok = type(found) in (float, int) and isclose(expected, found, rel_tol=2e-7, abs_tol=1e-8)
        if not ok:
            errors.append({"path": path, "expected": expected, "received": found})

    check([], reference, evidence)
    return {
        "status": "disagreed" if errors else "matched",
        "compared": checked,
        "differences": errors,
        "rtol": 2e-7,
        "atol": 1e-8,
    }
