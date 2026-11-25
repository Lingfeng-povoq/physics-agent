"""Statistics of predictions conditional on a single closure pseudodata draw."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from .dataset_comparison import _array, _factor, _ids, _order


@dataclass(frozen=True, eq=False)
class ClosureDiagnostics:
    """Prediction covariance uses R-1. Closure variance uses R."""

    point_ids: tuple
    member_ids: tuple
    covariance_label: str
    mean: np.ndarray
    sample_stddev: np.ndarray
    sample_covariance: np.ndarray
    correlation: np.ndarray
    chi2_members_vs_level1: np.ndarray
    chi2_mean_vs_level1: float
    chi2_law_vs_level1: float
    bias: float
    variance: float
    delta_chi2: float

    @property
    def npoints(self):
        return len(self.point_ids)


def closure_diagnostics(
    member_predictions, law, level1, covariance, *,
    point_ids, member_ids, covariance_ids, covariance_label,
):
    """Compute a one-experiment closure summary with explicit axes.

    Predictions are shaped (R, N), containing only error members, with no
    extra published central member. Law and Level-1 share the point axis.
    Supply both covariance axes in the same declared order. The reference
    covariance must be positive definite. It is used in all chi-squared
    calculations, which are normalized per point. Correlations involving
    constant predictions are undefined and returned as NaN.
    """
    points = _ids(point_ids, "point IDs")
    members = _ids(member_ids, "member IDs")
    if len(members) < 2:
        raise ValueError("Supply at least two error members")
    cov_ids = _ids(covariance_ids, "covariance IDs")
    numbering = _order(cov_ids, points, "profile and covariance point IDs")
    if not isinstance(covariance_label, str) or not covariance_label.strip():
        raise ValueError("Name the reference covariance definition explicitly")
    n, r = len(points), len(members)
    f = _array(member_predictions, (r, n), "member predictions")
    t = _array(law, (n,), "generating law")
    d1 = _array(level1, (n,), "Level-1 data")
    cov = _array(covariance, (n, n), "reference covariance")
    scale, lower, _, _ = _factor(cov[np.ix_(numbering, numbering)])

    def chi2_per_point(residual):
        white = solve_triangular(lower, (residual / scale).T, lower=True)
        return np.sum(white**2, axis=0) / n

    mean = f.mean(axis=0)
    deviations = f - mean
    # Exact constant columns can otherwise pick up a rounding residual in the mean.
    deviations[:, np.all(f == f[0], axis=0)] = 0.0
    sample_cov = deviations.T @ deviations / (r-1)
    sample_std = np.sqrt(sample_cov.diagonal())
    denom = np.outer(sample_std, sample_std)
    corr = np.full((n,n), np.nan)
    np.divide(sample_cov, denom, where=denom > 0, out=corr)
    member_chi2 = chi2_per_point(f - d1)
    central_chi2 = float(chi2_per_point(mean - d1))
    law_chi2 = float(chi2_per_point(t - d1))
    bias = float(chi2_per_point(mean - t))
    variance = float(chi2_per_point(deviations).mean())
    for array in (mean, sample_std, sample_cov, corr, member_chi2):
        array.setflags(write=False)
    return ClosureDiagnostics(points, members, covariance_label, mean, sample_std, sample_cov,
                              corr, member_chi2, central_chi2, law_chi2, bias, variance,
                              central_chi2 - law_chi2)
