"""Numerical reviewer. Takes only the frozen packet, never the primary calculation."""

import math

import numpy as np

from physics_agent.tools.review_runtime import limit_blas


def _q(correlation, residual):
    # A separate path from the primary Cholesky whitening and direct solves.
    values, vectors = np.linalg.eigh(correlation)
    if np.min(values) <= 0:
        raise ValueError("covariance is not positive definite")
    result = float(np.sum((vectors.T @ residual) ** 2 / values))
    if not math.isfinite(result):
        raise ValueError("non-finite quadratic form")
    return result


def _block(residual, labels, covariance, groups):
    n = residual.size
    if covariance.shape != (n, n) or not np.isfinite(covariance).all() or np.any(np.diag(covariance) <= 0):
        raise ValueError("invalid covariance axis or variance")
    scale = np.sqrt(np.diag(covariance))
    matrix = covariance / scale[:, None] / scale[None, :]
    if not np.allclose(matrix, matrix.T, atol=1e-12, rtol=1e-12):
        raise ValueError("asymmetric covariance")
    matrix = (matrix + matrix.T) / 2
    r = residual / scale
    full = _q(matrix, r)
    zero = _q(np.where(labels[:, None] == labels[None, :], matrix, 0), r)
    subtotal = 0.0
    for key in np.unique(labels):
        mask = labels == key
        q = _q(matrix[np.ix_(mask, mask)], r[mask])
        group = groups.setdefault(str(key), {"n": 0, "chi2": 0.0})
        group["n"] += int(mask.sum())
        group["chi2"] += q
        subtotal += q
    if not math.isclose(subtotal, zero, rel_tol=2e-7, abs_tol=1e-8):
        raise ValueError("zero-cross-process control disagrees with marginal solves")
    return {"n": n, "chi2": full, "zero_cross_process_chi2": zero, "delta_chi2": full - subtotal}


def _summarize(result):
    blocks, groups = result["blocks"], result["groups"]
    n = sum(row["n"] for row in blocks.values())
    full = math.fsum(row["chi2"] for row in blocks.values())
    subtotal = math.fsum(row["chi2"] for row in groups.values())
    control = math.fsum(row["zero_cross_process_chi2"] for row in blocks.values())
    result["total"] = {
        "n": n,
        "per_point": full / n,
        "process_weighted": subtotal / n,
        "zero_cross_process": control / n,
        "delta_chi2": full - subtotal,
    }
    shifts = {k: row["delta_chi2"] for k, row in blocks.items()}
    largest = max(shifts, key=lambda k: abs(shifts[k]))
    negative = ", ".join(f"{k} {v:+.6g}" for k, v in shifts.items() if v < -1e-8)
    return (
        f"Full {full / n:.10g}, grouped {subtotal / n:.10g}, zeroed {control / n:.10g}. "
        f"Largest absolute shift {largest} {shifts[largest]:+.6g}. Negative shifts: {negative or 'none'}."
    )


def solve(inputs):
    """Validate the common axes and solve each archived, independent block."""
    seen = set()
    evidence = {k: {"blocks": {}, "groups": {}} for k in ("exp", "t0")}
    with limit_blas():
        for path in sorted(inputs.iterdir()):
            with np.load(path, allow_pickle=False) as data:
                if path.suffix != ".npz" or set(data.files) != {
                    "point_id",
                    "process",
                    "D",
                    "T",
                    "C_exp",
                    "C_t0",
                }:
                    raise ValueError("unexpected review inputs")
                points, labels = data["point_id"], data["process"]
                d, t = data["D"], data["T"]
                if (
                    not points.size
                    or points.ndim != 1
                    or points.dtype.kind != "U"
                    or labels.dtype.kind != "U"
                    or points.shape != labels.shape
                    or points.shape != d.shape
                    or t.shape != d.shape
                    or not all(x.strip() for x in [*points, *labels])
                    or len(set(points)) != points.size
                    or seen.intersection(points)
                ):
                    raise ValueError(f"{path.stem}: inconsistent or overlapping point axes")
                seen.update(points)
                if any(x.dtype.kind not in "fiu" or not np.isfinite(x).all() for x in (d, t)):
                    raise ValueError("invalid data or prediction")
                r = d.astype(float) - t.astype(float)
                for kind, result in evidence.items():
                    cov = data["C_" + kind]
                    if cov.dtype.kind not in "fiu":
                        raise ValueError("invalid covariance type")
                    result["blocks"][path.stem] = _block(r, labels, cov.astype(float), result["groups"])
    if not seen:
        raise ValueError("empty point axis")
    summary = " ".join(f"{kind}: {_summarize(result)}" for kind, result in evidence.items())
    return {
        "evidence": evidence,
        "tools": {"numpy": np.__version__},
        "method": "Spectral quadratic forms on correlation matrices, principal submatrices and a separate zeroed solve.",
        "finding": summary
        + " Grouping removes cross-process correlations. The signed shift depends on residual directions.",
        "limitations": "Assumes the supplied common axes and independent experiment blocks. Does not identify individual nuisance sources or establish PDF equivalence.",
    }
