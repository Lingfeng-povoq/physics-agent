"""Fixed-covariance linear Hessian profiling on an explicitly scaled basis."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
import math

import numpy as np
from scipy.linalg import qr, solve_triangular

from .dataset_comparison import ExperimentalData, MemberPredictions, _array, _factor, _ids, _label, _order
from .pdf_derived import Ensemble, MemberValues, _finite
from .pdf_statistics import ONE_SIGMA_CL, hessian_confidence_scale


@dataclass(frozen=True)
class HessianBasis:
    """Published Hessian members with a declared native step in each coordinate."""

    ensemble: Ensemble
    native_steps: tuple[float, ...]
    coordinate_label: str
    gaussian_coordinate_cl: float | None = None

    def __post_init__(self):
        if not isinstance(self.ensemble, Ensemble) or self.ensemble.error_type not in ("symmhessian", "hessian"):
            raise ValueError("Require an ordinary symmetric or paired Hessian ensemble")
        _label(self.coordinate_label, "coordinate convention")
        steps = tuple(_finite(s, "native member step") for s in self.native_steps)
        if len(steps) != len(self.member_directions) or any(s <= 0 for s in steps):
            raise ValueError("Supply one positive native step per Hessian direction")
        object.__setattr__(self, "native_steps", steps)
        if self.gaussian_coordinate_cl is not None:
            cl = _finite(self.gaussian_coordinate_cl, "coordinate confidence level")
            if not 0 < cl < 100:
                raise ValueError("Gaussian coordinate confidence level must be between 0 and 100")
            object.__setattr__(self, "gaussian_coordinate_cl", cl)

    @classmethod
    def gaussian_sigma(cls, ensemble):
        """Express published member distances in Gaussian one-sigma coordinates."""
        if not isinstance(ensemble, Ensemble) or ensemble.error_type not in ("symmhessian", "hessian"):
            raise ValueError("Require an ordinary Hessian ensemble with a native confidence level")
        scale = hessian_confidence_scale(ensemble.native_confidence_level)
        ndir = (ensemble.size - 1) // (2 if ensemble.error_type == "hessian" else 1)
        return cls(ensemble, (1 / scale,) * ndir, "Gaussian one-sigma coordinates from published CL",
                   ONE_SIGMA_CL)

    @property
    def member_directions(self):
        if self.ensemble.error_type == "hessian":
            return tuple((plus, plus + 1) for plus in range(1, self.ensemble.size, 2))
        return tuple((member,) for member in range(1, self.ensemble.size))

    @property
    def direction_ids(self):
        return tuple(range(1, len(self.member_directions) + 1))

    def _response(self, values, labels):
        center = values[:, 0]
        steps = np.asarray(self.native_steps)
        if self.ensemble.error_type == "hessian":
            plus, minus = values[:, 1::2], values[:, 2::2]
            linear = (plus / 2 - minus / 2) / steps
            even = (plus / 2 + minus / 2 - center[:, None]) / steps**2
        else:
            linear = (values[:, 1:] - center[:, None]) / steps
            even = None
        shape = len(labels), len(steps)
        return HessianResponse(labels, _array(center, (len(labels),), "central observable"),
                               _array(linear, shape, "linear response"),
                               None if even is None else _array(even, shape, "paired even response"))

    def response(self, predictions):
        """Construct the response from aligned member predictions in their point order."""
        if not isinstance(predictions, MemberPredictions):
            raise TypeError("Supply MemberPredictions")
        if predictions.ensemble != self.ensemble:
            raise ValueError("Predictions must use the same verified Hessian ensemble")
        return self._response(predictions.values, predictions.point_ids)


@dataclass(frozen=True, eq=False)
class HessianResponse:
    labels: tuple
    center: np.ndarray
    linear: np.ndarray
    even: np.ndarray | None


def _norm_ratio(even, linear):
    """Use None for nonzero even response with a vanishing linear comparator."""
    if linear == 0:
        return 0.0 if even == 0 else None
    ratio = float(even / linear)
    return ratio if math.isfinite(ratio) else None


def _exceeds(ratio, threshold):
    return ratio is None or ratio > threshold


@dataclass(frozen=True, eq=False)
class HessianProfile:
    basis: HessianBasis
    dataset_identity: str
    covariance_label: str
    point_ids: tuple
    penalty_label: str
    data: np.ndarray
    experimental_covariance: np.ndarray
    prior_penalty: np.ndarray
    prior_parameter_covariance: np.ndarray
    posterior_parameter_covariance: np.ndarray
    prior_prediction: np.ndarray
    response_matrix: np.ndarray
    parameter_shift: np.ndarray
    posterior_prediction: np.ndarray
    prior_data_chi2: float
    posterior_data_chi2: float
    penalty_chi2: float
    objective: float
    diagnostics: dict

    def as_dict(self):
        """Return JSON-compatible profiling inputs, solution and diagnostics."""
        result = {field.name: getattr(self, field.name) for field in fields(self)}
        result.update(schema_version=1, basis=asdict(self.basis), direction_ids=self.basis.direction_ids,
                      member_directions=self.basis.member_directions)
        return {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in result.items()}

    def propagate(self, observables):
        """Propagate stored observable responses with the same basis and parameter posterior."""
        if not isinstance(observables, Mapping) or not observables:
            raise ValueError("Supply named Hessian MemberValues observables")
        labels = _ids(observables, "Observable labels")
        values = tuple(observables.values())
        if any(not isinstance(v, MemberValues) or v.ensemble != self.basis.ensemble for v in values):
            raise ValueError("Observables must use the same verified Hessian ensemble")
        response = self.basis._response(np.array([v.values for v in values]), labels)
        j = response.linear
        shift = j @ self.parameter_shift
        prior = j @ self.prior_parameter_covariance @ j.T
        posterior = j @ self.posterior_parameter_covariance @ j.T
        even_shift = None if response.even is None else response.even @ self.parameter_shift**2
        n = len(labels)
        result = {
            "labels": list(labels),
            "linear_response": j.tolist(),
            "prior_center": response.center.tolist(),
            "posterior_center": _array(response.center + shift, (n,), "posterior center").tolist(),
            "prior_sigma": _array(np.sqrt(np.diag(prior)), (n,), "prior sigma").tolist(),
            "posterior_sigma": _array(np.sqrt(np.diag(posterior)), (n,), "posterior sigma").tolist(),
            "prior_covariance": _array(prior, (n, n), "prior observable covariance").tolist(),
            "posterior_covariance": _array(posterior, (n, n), "posterior observable covariance").tolist(),
            "paired_even_shift_diagnostic": None if even_shift is None else
                _array(even_shift, (n,), "observable diagnostic shift").tolist(),
            "paired_even_to_linear_shift_ratio": None if even_shift is None else [
                _norm_ratio(abs(even), abs(linear)) for even, linear in zip(even_shift, shift, strict=True)],
            "method": "linear propagation of the observable's own member response",
        }
        return result


def profile_dataset(data, predictions, basis, *, penalty, penalty_label, penalty_direction_ids=None,
                    native_step_limit=1.0, even_fraction_limit=0.25):
    """Fit a fixed covariance Gaussian linear response with a declared SPD precision."""
    if not isinstance(data, ExperimentalData) or not isinstance(predictions, MemberPredictions):
        raise TypeError("Supply ExperimentalData and MemberPredictions")
    if not isinstance(basis, HessianBasis):
        raise TypeError("Supply a HessianBasis")
    if data.identity != predictions.dataset_identity:
        raise ValueError("Data and prediction identities do not match")
    _label(penalty_label, "prior penalty prescription")
    limit = _finite(native_step_limit, "native step diagnostic limit")
    fraction = _finite(even_fraction_limit, "response diagnostic fraction")
    if limit <= 0 or fraction <= 0:
        raise ValueError("Diagnostic limits must be positive")

    response = basis.response(predictions)
    order = _order(response.labels, data.point_ids, "Prediction and data point IDs")
    central, j = response.center[order], response.linear[order]
    count = len(basis.direction_ids)
    prior_penalty = _array(penalty, (count, count), "prior penalty")
    if penalty_direction_ids is not None:
        directions = _ids(penalty_direction_ids, "Penalty direction IDs")
        if any(type(id_) is not int for id_ in directions):
            raise ValueError("Penalty direction IDs must be integers")
        perm = _order(directions, basis.direction_ids, "Penalty direction IDs")
        prior_penalty = _array(prior_penalty[np.ix_(perm, perm)], (count, count), "aligned prior penalty")
    try:
        ps, pl, pc, pa = _factor(prior_penalty)
    except ValueError as exc:
        raise ValueError(f"Prior penalty: {exc}") from exc
    p_root = ps[:, None] * pl
    scale, lower, cc, ca = _factor(data.covariance)

    def white(array):
        equilibration = scale if array.ndim == 1 else scale[:, None]
        return solve_triangular(lower, array / equilibration, lower=True)

    residual = white(data.values - central)
    design = white(j)
    # QR of the augmented least-squares problem keeps the system unsquared.
    q, upper = qr(np.vstack((design, p_root.T)), mode="economic")
    shift = solve_triangular(upper, q.T @ np.r_[residual, np.zeros(count)])
    inverse = solve_triangular(upper, np.eye(count))
    posterior = inverse @ inverse.T
    prior_inverse = solve_triangular(p_root.T, np.eye(count))
    prior = prior_inverse @ prior_inverse.T
    pulls = shift / np.sqrt(np.diag(prior))
    native_pulls = shift / np.asarray(basis.native_steps)
    remainder = residual - design @ shift
    penalty_vector = p_root.T @ shift
    chi = float(remainder @ remainder)
    prior_chi, penalty_chi = float(residual @ residual), float(penalty_vector @ penalty_vector)
    if not all(map(math.isfinite, (prior_chi, chi, penalty_chi, chi + penalty_chi))):
        raise ValueError("Nonfinite objective")

    diagnostics = {
        "scaled_data_condition_number": cc, "scaled_penalty_condition_number": pc,
        "scaled_data_asymmetry": ca, "scaled_penalty_asymmetry": pa,
        "standardized_prior_pulls": pulls.tolist(), "native_step_pulls": native_pulls.tolist(),
        "native_step_limit": limit, "even_fraction_limit": fraction,
        "native_steps_exceeded": [i for i, p in zip(basis.direction_ids, native_pulls, strict=True)
                                  if abs(p) > limit],
        "paired_even_response_available": response.even is not None,
    }
    if response.even is not None:
        even = response.even[order]
        steps = np.asarray(basis.native_steps)
        fractions = [_norm_ratio(x, y) for x, y in zip(
            np.linalg.norm(white(even * steps**2), axis=0),
            np.linalg.norm(design * steps, axis=0), strict=True)]
        update_ratio = _norm_ratio(np.linalg.norm(white(even @ shift**2)), np.linalg.norm(design @ shift))
        diagnostics.update(paired_native_step_even_fractions=fractions,
                           large_even_response_directions=[i for i, r in zip(basis.direction_ids, fractions, strict=True)
                                                          if _exceeds(r, fraction)],
                           paired_even_shift_at_profile=(even @ shift**2).tolist(),
                           paired_even_fraction_at_profile=update_ratio,
                           large_even_response_at_profile=_exceeds(update_ratio, fraction))

    n = len(data.point_ids)
    return HessianProfile(
        basis, data.identity, data.covariance_label, data.point_ids, penalty_label,
        data.values, data.covariance, prior_penalty,
        _array(prior, (count, count), "prior covariance"),
        _array(posterior, (count, count), "posterior covariance"),
        _array(central, (n,), "prior prediction"), _array(j, (n, count), "response matrix"),
        _array(shift, (count,), "parameter shift"),
        _array(central + j @ shift, (n,), "posterior prediction"), prior_chi, chi, penalty_chi,
        chi + penalty_chi, diagnostics,
    )
