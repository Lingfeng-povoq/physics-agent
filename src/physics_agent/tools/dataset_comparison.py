"""Aligned fixed-covariance data--theory comparisons; no FK or covariance model."""

from dataclasses import asdict, dataclass
from numbers import Integral

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from .pdf_derived import Ensemble, MemberValues


def _label(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Supply explicit {name}")
    return value


def _ids(values, name):
    ids = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (Integral, str)):
            raise ValueError(f"{name} must be integer or nonempty string IDs")
        if isinstance(value, str) and not value.strip():
            raise ValueError(f"Empty {name}")
        ids.append(int(value) if isinstance(value, Integral) else value)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f"{name} must be nonempty and unique")
    return tuple(ids)


def _array(values, shape, name):
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numeric values")
    a = np.array(raw, dtype=float, copy=True)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Invalid shape or nonfinite values: {name}; expected {shape}")
    a.setflags(write=False)
    return a


def _order(source, target, name):
    if set(source) != set(target):
        raise ValueError(f"{name} do not match exactly")
    index = {key: i for i, key in enumerate(source)}
    return [index[key] for key in target]


def _factor(cov):
    # Diagonal equilibration is only a change of variables, not regularization.
    if np.any(np.diag(cov) <= 0):
        raise ValueError("Covariance diagonal must be positive")
    scale = np.sqrt(np.diag(cov))
    corr = (cov / scale[:, None]) / scale[None, :]
    if not np.isfinite(corr).all():
        raise ValueError("Nonfinite scaled covariance")
    asymmetry = float(np.max(np.abs(corr - corr.T)))
    if asymmetry > 1e-12:
        raise ValueError("Covariance is not symmetric")
    corr = corr / 2 + corr.T / 2
    try:
        lower = cholesky(corr, lower=True)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Covariance is not positive definite; no automatic regularization") from exc
    return scale, lower, float(np.linalg.cond(corr)), asymmetry


def _whiten(covariance, residuals):
    """Whiten point-major residual columns using the same fixed metric."""
    scale, lower, condition, asymmetry = _factor(covariance)
    white = solve_triangular(lower, residuals / scale[:, None], lower=True)
    return white, condition, asymmetry


@dataclass(frozen=True, eq=False)
class ExperimentalData:
    """One retained data selection with a fixed, explicitly labelled covariance.

    covariance_ids labels both covariance axes in their supplied order. The
    adapter must check the actual row and column labels before construction.
    identity must identify the same data/variant/selection in predictions;
    it is established by the caller from input provenance, not by this core.
    """

    identity: str
    point_ids: tuple
    values: np.ndarray
    covariance_ids: tuple
    covariance: np.ndarray
    covariance_label: str

    def __post_init__(self):
        _label(self.identity, "dataset identity")
        _label(self.covariance_label, "covariance prescription")
        ids = _ids(self.point_ids, "data point IDs")
        cids = _ids(self.covariance_ids, "covariance point IDs")
        n = len(ids)
        order = _order(cids, ids, "Covariance and data point IDs")
        cov = _array(self.covariance, (n, n), "covariance")
        cov = _array(cov[np.ix_(order, order)], (n, n), "aligned covariance")
        _factor(cov)
        object.__setattr__(self, "point_ids", ids)
        object.__setattr__(self, "covariance_ids", ids)
        object.__setattr__(self, "values", _array(self.values, (n,), "data"))
        object.__setattr__(self, "covariance", cov)


@dataclass(frozen=True, eq=False)
class MemberPredictions:
    """Point-major native predictions, with explicit point and member labels."""

    dataset_identity: str
    ensemble: Ensemble
    point_ids: tuple
    member_ids: tuple
    values: np.ndarray

    def __post_init__(self):
        _label(self.dataset_identity, "dataset identity")
        if not isinstance(self.ensemble, Ensemble):
            raise TypeError("Supply an Ensemble")
        ids = _ids(self.point_ids, "prediction point IDs")
        members = _ids(self.member_ids, "member IDs")
        if any(type(m) is not int for m in members):
            raise ValueError("Member IDs must be integers")
        canonical = tuple(range(self.ensemble.size))
        order = _order(members, canonical, "Complete ensemble member IDs")
        shape = (len(ids), len(canonical))
        a = _array(self.values, shape, "predictions")
        object.__setattr__(self, "point_ids", ids)
        object.__setattr__(self, "member_ids", canonical)
        object.__setattr__(self, "values", _array(a[:, order], shape, "aligned predictions"))


def compare_dataset(data, predictions, *, groups=None, replica_ddof=0, confidence_level=None):
    """Return member-resolved chi2 for all points and marginal subgroups.

    Each subgroup uses its principal covariance submatrix, NOT a slice of the
    inverse full covariance. Subgroup chi2 values need not sum to full chi2.
    Member 0 and the replica mean are distinct conventions. The covariance
    is fixed for every member; no PDF uncertainty is added automatically.
    """
    if not isinstance(data, ExperimentalData) or not isinstance(predictions, MemberPredictions):
        raise TypeError("Supply ExperimentalData and MemberPredictions")
    if data.identity != predictions.dataset_identity:
        raise ValueError("Data and prediction identities do not match")
    order = _order(predictions.point_ids, data.point_ids, "Prediction and data point IDs")
    aligned = predictions.values[order, :]
    e = predictions.ensemble
    summary_options = dict(replica_ddof=replica_ddof, confidence_level=confidence_level)
    selections = {"all": data.point_ids}
    for name, requested in (groups or {}).items():
        _label(name, "group name")
        if name == "all":
            raise ValueError("Group name 'all' is reserved")
        wanted = set(_ids(requested, "group point IDs"))
        if not wanted <= set(data.point_ids):
            raise ValueError(f"Unknown point in group {name}")
        selections[name] = tuple(i for i in data.point_ids if i in wanted)
    by_id = {key: i for i, key in enumerate(data.point_ids)}
    results = {}
    for name, ids in selections.items():
        idx = [by_id[key] for key in ids]
        c = data.covariance[np.ix_(idx, idx)]
        residual = aligned[idx, :] - data.values[idx, None]
        whitened, condition, asymmetry = _whiten(c, residual)
        chi = np.sum(whitened**2, axis=0)
        obs = MemberValues(e, dict(enumerate(chi)))
        summary = obs.summary(**summary_options)
        mean_prediction_chi = None
        if e.error_type == "replicas":
            mean_prediction_chi = float(np.sum(np.mean(whitened[:, 1:], axis=1)**2))
            if not np.isfinite(mean_prediction_chi):
                raise ValueError("Nonfinite chi2 of replica-mean prediction")
        results[name] = {
            "point_ids": list(ids), "npoints": len(ids),
            "chi2_members": obs.as_dict(), "chi2_member0": obs.values[0],
            "chi2_member0_per_point": obs.values[0] / len(ids),
            "chi2_member_summary": summary,
            "chi2_at_replica_mean_prediction": mean_prediction_chi,
            "scaled_covariance_condition_number": condition,
            "max_scaled_covariance_asymmetry": asymmetry,
        }
    return {
        "schema_version": 1, "dataset_identity": data.identity,
        "ensemble": asdict(e), "covariance_label": data.covariance_label,
        "covariance_policy": "fixed for all members; marginal subgroup covariance",
        "point_ids": list(data.point_ids), "member_ids": list(predictions.member_ids),
        "data": data.values.tolist(), "covariance": data.covariance.tolist(),
        "predictions": aligned.tolist(),
        "prediction_summaries": [MemberValues(e, dict(enumerate(row))).summary(**summary_options)
                                 for row in aligned],
        "groups": results,
    }
