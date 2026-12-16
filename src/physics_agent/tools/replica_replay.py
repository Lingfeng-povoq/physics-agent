"""Fixed-covariance replay of unweighted error replicas and a stored prediction mean."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import zip_longest
import json
import math

import numpy as np

from .dataset_comparison import ExperimentalData, _array, _ids, _label, _whiten
from .pdf_derived import Ensemble


@dataclass(frozen=True, eq=False)
class PredictionBlock:
    """A full error axis, separate native prediction mean and optional true member 0.

    Ensemble.size includes member zero even if its convolution is unavailable.
    Arrays are point-major. The producer establishes the identity of each column.
    """

    dataset_identity: str
    ensemble: Ensemble
    point_ids: tuple
    member_ids: tuple
    values: np.ndarray
    native_mean: np.ndarray
    member0: np.ndarray | None = None

    def __post_init__(self):
        _label(self.dataset_identity, "dataset identity")
        if not isinstance(self.ensemble, Ensemble) or self.ensemble.error_type != "replicas":
            raise ValueError("Need an unweighted replica ensemble")
        ids = _ids(self.point_ids, "point IDs")
        members = _ids(self.member_ids, "error member IDs")
        if members != tuple(range(1, self.ensemble.size)):
            raise ValueError("Supply the complete ordered error members 1..N, excluding member 0")
        values = _array(self.values, (len(ids), len(members)), "error predictions")
        mean = _array(self.native_mean, (len(ids),), "native replica prediction mean")
        # Use precision of the supplied arrays, including native float32 reductions.
        eps = max(np.finfo(a.dtype).eps if a.dtype.kind == "f" else np.finfo(float).eps
                  for a in map(np.asarray, (self.values, self.native_mean)))
        scaled = np.max(np.abs(values), axis=1)
        error = np.abs(mean - values.mean(axis=1))
        bad = np.flatnonzero(error > min(1e-5, (len(members) + 2) * eps) * scaled)
        if bad.size:
            raise ValueError(f"{self.dataset_identity}: wrong prediction mean at {ids[bad[0]]}")
        if self.member0 is not None:
            object.__setattr__(self, "member0", _array(self.member0, (len(ids),), "member 0"))
        object.__setattr__(self, "point_ids", ids)
        object.__setattr__(self, "member_ids", members)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "native_mean", mean)

    def column_hashes(self):
        """Bind canonical float64 values to their ordered points, set and member IDs."""
        labels = [self.dataset_identity, self.ensemble.identity, self.point_ids]
        prefix = sha256(json.dumps(labels, separators=(",", ":")).encode()).digest()
        return {str(m): sha256(prefix + m.to_bytes(8) + col.astype("<f8").tobytes()).hexdigest()
                for m, col in zip(self.member_ids, self.values.T, strict=True)}

    def verify_columns(self, expected):
        """Use a separately trusted receipt, never derive it from the input under test."""
        actual = self.column_hashes()
        if set(actual) != set(expected):
            raise ValueError(f"{self.dataset_identity}: column receipt has different member IDs")
        for i, digest in actual.items():
            if expected[i] != digest:
                raise ValueError(f"{self.dataset_identity}: changed prediction column for member {i}")


def _q(residual, cov):
    return float(residual @ np.linalg.solve(cov, residual))


def _check(actual, expected, label):
    if not math.isclose(actual, expected, rel_tol=2e-7, abs_tol=1e-8):
        raise ValueError(f"{label}: {actual} disagrees with {expected}")


def score_block(data, predictions, process_by_id):
    """Compute full chi2, marginal chi2 and the zero-cross-process control.

    Inputs must already share the same ordered point axis. A process is a
    partition of this axis, not an assumption about covariance independence.
    """
    if not isinstance(data, ExperimentalData) or not isinstance(predictions, PredictionBlock):
        raise TypeError("Supply ExperimentalData and a PredictionBlock")
    if data.identity != predictions.dataset_identity:
        raise ValueError("Data and prediction identities do not match")
    if data.point_ids != predictions.point_ids:
        pairs = zip_longest(data.point_ids, predictions.point_ids)
        a, b = next((a, b) for a, b in pairs if a != b)
        raise ValueError(f"{data.identity}: point axis mismatch, expected {a}, got {b}")
    if set(process_by_id) != set(data.point_ids):
        raise ValueError("Process partition must cover every point exactly once")
    labels = np.array([_label(process_by_id[k], "process") for k in data.point_ids])
    stored = predictions.native_mean - data.values
    inputs = [stored, predictions.values - data.values[:, None]]
    if predictions.member0 is not None:
        inputs.append(predictions.member0 - data.values)
    white, condition, asymmetry = _whiten(data.covariance, np.column_stack(inputs))
    full = float(white[:, 0] @ white[:, 0])
    _check(full, _q(stored, data.covariance), f"{data.identity}: direct solve")
    replicas = white[:, 1:predictions.ensemble.size]
    mean = replicas.mean(axis=1)
    individual = np.sum(replicas**2, axis=0)
    leave = (replicas.sum(axis=1, keepdims=True) - replicas) / (replicas.shape[1] - 1)
    groups = {}
    for key in np.unique(labels):
        idx = np.flatnonzero(labels == key)
        groups[str(key)] = {"n": int(idx.size),
                            "chi2": _q(stored[idx], data.covariance[np.ix_(idx, idx)])}
    marginal = sum(group["chi2"] for group in groups.values())
    blocked = np.where(labels[:, None] == labels[None, :], data.covariance, 0.0)
    control = _q(stored, blocked)
    _check(control, marginal, f"{data.identity}: process partition")
    return {
        "identity": data.identity, "ensemble": predictions.ensemble.identity,
        "covariance": data.covariance_label, "n": len(labels),
        "member_ids": list(predictions.member_ids), "central_kind": "native_replica_mean",
        "chi2": full, "groups": groups, "zero_cross_process_chi2": control,
        "delta_chi2": full - marginal, "chi2_at_float64_mean": float(mean @ mean),
        "chi2_by_member": individual.tolist(),
        "chi2_leave_one_out": np.sum(leave**2, axis=0).tolist(),
        "chi2_member0": None if predictions.member0 is None else float(white[:, -1] @ white[:, -1]),
        "scaled_condition": condition, "max_scaled_asymmetry": asymmetry,
    }


def combine_independent_blocks(blocks):
    """Sum numerators for disjoint, independently established experiment blocks."""
    blocks = list(blocks)
    if not blocks or len({b["identity"] for b in blocks}) != len(blocks):
        raise ValueError("Require nonempty distinct independent blocks")
    first = blocks[0]
    for field in ("ensemble", "member_ids", "central_kind", "covariance"):
        if any(b[field] != first[field] for b in blocks):
            raise ValueError(f"Mixed {field} across blocks")
    n = sum(b["n"] for b in blocks)
    groups = {}
    for block in blocks:
        for key, row in block["groups"].items():
            group = groups.setdefault(key, {"chi2": 0.0, "n": 0})
            group["chi2"] += row["chi2"]
            group["n"] += row["n"]
    for row in groups.values():
        row["per_point"] = row["chi2"] / row["n"]
    total = sum(b["chi2"] for b in blocks)
    marginal = sum(row["chi2"] for row in groups.values())
    member_q = np.sum([b["chi2_by_member"] for b in blocks], axis=0) / n
    leave = np.sum([b["chi2_leave_one_out"] for b in blocks], axis=0) / n
    zero = [b["chi2_member0"] for b in blocks]
    return {
        "ensemble": first["ensemble"], "covariance": first["covariance"],
        "central_kind": first["central_kind"], "member_ids": first["member_ids"],
        "n": n, "chi2": total, "per_point": total / n, "groups": groups,
        "process_weighted": marginal / n, "delta_chi2": total - marginal,
        "zero_cross_process": sum(b["zero_cross_process_chi2"] for b in blocks) / n,
        "member0_per_point": None if None in zero else sum(zero) / n,
        "q_at_float64_mean": sum(b["chi2_at_float64_mean"] for b in blocks) / n,
        "q_by_member": member_q.tolist(), "mean_member_q": float(member_q.mean()),
        "leave_one_out_range": [float(leave.min()), float(leave.max())],
    }
