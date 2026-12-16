"""Compare fixed-grid and direct network predictions without retraining or changing vetoes."""

import numpy as np

from physics_agent.tools.review_runtime import limit_blas


def _round(data):
    network, grid = data["network"], data["evolved"]
    candidates, published = data["planned_replicas"], data["postfit_origins"]
    real, cov = data["real"], data["cov_fit"]
    n = real.size
    points = list(zip(data["dataset"], data["point_id"], strict=True))
    if not (
        n
        and real.shape == (n,)
        and len(points) == len(set(points)) == n
        and candidates.ndim == published.ndim == 1
        and candidates.size
        and candidates.dtype.kind in "iu"
        and published.dtype.kind in "iu"
        and len(set(candidates)) == len(candidates)
        and len(set(published)) == len(published)
        and set(published) <= set(candidates)
        and network.shape == grid.shape == (len(candidates), n)
        and cov.shape == (n, n)
        and np.allclose(cov, cov.T, atol=1e-14, rtol=1e-12)
        and all(np.isfinite(x).all() for x in (network, grid, real, cov))
    ):
        raise ValueError("invalid observation, candidate, member or covariance axis")
    # Difference of two quadratic forms, evaluated as one bilinear form.
    np.linalg.cholesky(cov)
    delta = grid - network
    shifts = np.sum(delta * np.linalg.solve(cov, (grid + network - 2 * real).T).T, axis=1) / n
    members = {c: i for i, c in enumerate(published, 1)}
    rows = {}
    for i, candidate in enumerate(candidates):
        failed = np.flatnonzero(np.abs(delta[i]) > 3e-6 * (1 + np.abs(network[i])))
        rows[str(candidate)] = {
            "n": n,
            "published_error_member_or_zero": members.get(candidate, 0),
            "max_abs": float(np.max(np.abs(delta[i]))),
            "delta_chi2_per_point": float(shifts[i]),
            "failures": {
                "count": int(failed.size),
                **{f"{points[j][0]}/{points[j][1]}": float(delta[i, j]) for j in failed},
            },
        }
    return rows


def solve(inputs):
    evidence = {}
    warnings = []
    with limit_blas():
        for path in sorted(inputs.iterdir()):
            with np.load(path, allow_pickle=False) as data:
                evidence[path.stem] = rows = _round(data)
            for candidate, row in rows.items():
                if row["failures"]["count"]:
                    warnings.append(
                        f"{path.stem} candidate {candidate}, {row['failures']['count']} points, "
                        f"grid minus network chi2/point {row['delta_chi2_per_point']:+.9g}"
                    )
    return {
        "tools": {"numpy": np.__version__},
        "evidence": evidence,
        "method": "Per-point residual gate and bilinear difference using each round's fitting covariance.",
        "finding": "Outside original tolerance: " + (", ".join(warnings) or "none"),
        "limitations": "Stored predictions only. A matched discrepancy still requires interpretation. No veto, acceptance or tolerance was changed.",
    }
