"""Member-aligned algebra for already evaluated PDF observables.

The caller establishes the input ensemble identity from provenance. Member
numbers from distinct ensembles must not be paired simply because they match.
This module neither evaluates PDFs nor changes their positivity prescription.
"""

from collections.abc import Mapping
from dataclasses import dataclass
import math
from numbers import Integral, Real
from statistics import fmean

from .pdf_statistics import ERROR_TYPES, hessian_confidence_scale, summarize_members


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return value


@dataclass(frozen=True)
class Ensemble:
    """Explicit identity of a complete, unweighted native PDF error ensemble.

    identity must be established by the caller from the set, member mapping,
    release/input fingerprints and relevant evaluation settings. It is not
    inferred from the number of members or checked against grid files here.
    size includes member 0. Hessian confidence level must be known explicitly.
    """

    identity: str
    size: int
    error_type: str
    native_confidence_level: float | None = None

    def __post_init__(self):
        if not isinstance(self.identity, str) or not self.identity.strip():
            raise ValueError("Supply an explicit ensemble identity")
        if not isinstance(self.error_type, str) or self.error_type not in ERROR_TYPES:
            raise ValueError("Unsupported error representation; use its native prescription")
        if type(self.size) is not int or self.size < (3 if self.error_type == "replicas" else 2):
            raise ValueError("Invalid complete ensemble size (including member 0)")
        if self.error_type == "replicas":
            if self.native_confidence_level is not None:
                raise ValueError("Do not attach a Hessian confidence level to replicas")
        else:
            cl = _finite(self.native_confidence_level, "native confidence level")
            if not 0 < cl < 100:
                raise ValueError("Hessian native confidence level must be between 0 and 100")
            if self.error_type == "hessian" and (self.size - 1) % 2:
                raise ValueError("Hessian error members must form complete ordered pairs")
            object.__setattr__(self, "native_confidence_level", cl)


@dataclass(frozen=True, init=False)
class MemberValues:
    """Immutable finite values of exactly members 0..size-1 of one ensemble."""

    ensemble: Ensemble
    values: tuple[float, ...]

    def __init__(self, ensemble: Ensemble, members: Mapping[int, Real]):
        if not isinstance(ensemble, Ensemble):
            raise TypeError("ensemble must be an Ensemble")
        if not isinstance(members, Mapping):
            raise TypeError("Supply values keyed by actual PDF member ID")
        if any(isinstance(k, bool) or not isinstance(k, Integral) for k in members):
            raise ValueError("Member IDs must be integers")
        if set(members) != set(range(ensemble.size)):
            raise ValueError("Expected the complete set of member IDs 0..size-1")
        values = tuple(_finite(members[k], f"member {k}") for k in range(ensemble.size))
        object.__setattr__(self, "ensemble", ensemble)
        object.__setattr__(self, "values", values)

    def as_dict(self):
        return dict(enumerate(self.values))

    def summary(self, *, replica_ddof=1, confidence_level=None):
        """Use the existing native-representation uncertainty implementation."""
        return summarize_members(
            self.values, self.ensemble.error_type, replica_ddof=replica_ddof,
            native_confidence_level=self.ensemble.native_confidence_level,
            confidence_level=confidence_level,
        )


def _same_ensemble(first, second):
    if not isinstance(first, MemberValues) or not isinstance(second, MemberValues):
        raise TypeError("Supply MemberValues operands")
    if first.ensemble != second.ensemble:
        raise ValueError("Cannot pair different ensembles without a joint-member model")


def linear_combination(terms):
    """Sum (coefficient, MemberValues) terms before propagating uncertainties.

    The caller is responsible for physical units and observable compatibility.
    """
    terms = tuple(terms)
    if not terms:
        raise ValueError("Supply at least one term")
    first = terms[0][1]
    checked = []
    for coefficient, observable in terms:
        _same_ensemble(first, observable)
        checked.append((_finite(coefficient, "coefficient"), observable))
    return MemberValues(first.ensemble, {
        k: math.fsum(c * observable.values[k] for c, observable in checked)
        for k in range(first.ensemble.size)
    })


@dataclass(frozen=True)
class RatioResult:
    """Diagnostic result retaining every member, even undefined quotients.

    None denotes a mathematically undefined or non-finite floating quotient.
    No member is silently removed. A finite but unstable ratio may still have
    formal statistics; their physical interpretation needs a separate decision.
    """

    ensemble: Ensemble
    values: tuple[float | None, ...]
    zero_denominator_members: tuple[int, ...]
    near_zero_denominator_members: tuple[int, ...]
    negative_denominator_members: tuple[int, ...]
    positive_denominator_members: tuple[int, ...]
    nonfinite_quotient_members: tuple[int, ...]
    denominator_atol: float
    denominator_rtol: float
    denominator_scale: float
    denominator_threshold: float
    min_abs_denominator: float
    min_abs_denominator_members: tuple[int, ...]

    @property
    def complete(self):
        return all(value is not None for value in self.values)

    @property
    def denominator_has_both_signs(self):
        return bool(self.negative_denominator_members and self.positive_denominator_members)

    def as_dict(self):
        return dict(enumerate(self.values))

    def as_observable(self):
        if not self.complete:
            raise ValueError("Ratio is undefined for some members; no complete ensemble summary")
        return MemberValues(self.ensemble, self.as_dict())


def ratio(numerator, denominator, *, denominator_atol=0.0, denominator_rtol=0.0):
    """Divide aligned members; report denominator diagnostics without clipping.

    The diagnostic threshold is atol + rtol * max(abs(denominator members)),
    in the denominator's units. A nonzero denominator below the threshold is
    flagged, not modified. Defaults flag exact zeros only; no universal
    near-zero scale is assumed. Include member 0 in all diagnostics.
    """
    _same_ensemble(numerator, denominator)
    atol = _finite(denominator_atol, "denominator_atol")
    rtol = _finite(denominator_rtol, "denominator_rtol")
    if atol < 0 or rtol < 0:
        raise ValueError("Denominator diagnostic tolerances must be nonnegative")
    scale = max(map(abs, denominator.values))
    threshold = _finite(atol + rtol * scale, "denominator threshold")
    zero, near, negative, positive, overflow, result = [], [], [], [], [], []
    for k, (n, d) in enumerate(zip(numerator.values, denominator.values)):
        if d == 0.0:
            zero.append(k)
            result.append(None)
            continue
        (negative if d < 0 else positive).append(k)
        if abs(d) <= threshold:
            near.append(k)
        try:
            value = n / d
        except OverflowError:
            value = math.inf
        if not math.isfinite(value):
            overflow.append(k)
            result.append(None)
        else:
            result.append(value)
    min_abs = min(map(abs, denominator.values))
    return RatioResult(
        numerator.ensemble, tuple(result), tuple(zero), tuple(near), tuple(negative),
        tuple(positive), tuple(overflow), atol, rtol, scale, threshold,
        min_abs, tuple(k for k, d in enumerate(denominator.values) if abs(d) == min_abs),
    )


def _replicas(observable):
    if not isinstance(observable, MemberValues):
        raise TypeError("Supply MemberValues")
    if observable.ensemble.error_type != "replicas":
        raise ValueError("This operation is defined here only for unweighted replicas")
    return observable.values[1:]


def replica_quantiles(observable, probabilities=(0.16, 0.5, 0.84)):
    """Empirical quantiles (linear interpolation at (N-1)p), excluding member 0."""
    ordered = sorted(_replicas(observable))
    results = {}
    for probability in probabilities:
        p = _finite(probability, "quantile probability")
        if not 0 <= p <= 1:
            raise ValueError("Quantile probability must be between 0 and 1")
        position = (len(ordered) - 1) * p
        lo, hi = math.floor(position), math.ceil(position)
        fraction = position - lo
        results[p] = math.fsum(((1 - fraction) * ordered[lo], fraction * ordered[hi]))
    return results


def replica_covariance(first, second, *, ddof=1):
    """Covariance of paired replicas; not covariance of the estimated means."""
    _same_ensemble(first, second)
    a, b = _replicas(first), _replicas(second)
    if type(ddof) is not int or ddof not in (0, 1):
        raise ValueError("ddof must be 0 or 1")
    ma, mb = fmean(a), fmean(b)
    cov = math.fsum((x - ma) * (y - mb) for x, y in zip(a, b)) / (len(a) - ddof)
    return _finite(cov, "covariance")


def replica_correlation(first, second):
    """Pearson correlation of paired replicas, or None for zero variance."""
    cov = replica_covariance(first, second)
    va = replica_covariance(first, first)
    vb = replica_covariance(second, second)
    if va == 0.0 or vb == 0.0:
        return None
    corr = _finite(cov / math.sqrt(va) / math.sqrt(vb), "correlation")
    if abs(corr) > 1 + 1e-12:
        raise ValueError("Numerically inconsistent correlation")
    return max(-1.0, min(1.0, corr))


def _hessian_displacements(observable):
    values = observable.values
    if observable.ensemble.error_type == "symmhessian":
        return tuple(value - values[0] for value in values[1:])
    return tuple((plus - minus) / 2 for plus, minus in zip(values[1::2], values[2::2], strict=True))


def member_covariance(first, second, *, replica_ddof=1, confidence_level=None):
    """Paired replica covariance or symmetric Hessian eigenvector covariance.

    Hessian covariance uses the CL-scaled dot product of displacements.
    Paired Hessian displacements are half-differences of ordered variations.
    """
    _same_ensemble(first, second)
    if first.ensemble.error_type == "replicas":
        if confidence_level is not None:
            raise ValueError("Confidence-level scaling applies to Hessian covariance only")
        return replica_covariance(first, second, ddof=replica_ddof)
    scale = hessian_confidence_scale(first.ensemble.native_confidence_level, confidence_level)
    covariance = math.fsum(a * b for a, b in
                           zip(_hessian_displacements(first), _hessian_displacements(second), strict=True))
    return _finite(covariance * scale**2, "Hessian covariance")


def member_correlation(first, second):
    """Paired replica Pearson or Hessian eigenvector correlation."""
    _same_ensemble(first, second)
    if first.ensemble.error_type == "replicas":
        return replica_correlation(first, second)
    first = _hessian_displacements(first)
    second = _hessian_displacements(second)
    norm_first, norm_second = math.hypot(*first), math.hypot(*second)
    if not norm_first or not norm_second:
        return None
    value = math.fsum((a / norm_first) * (b / norm_second) for a, b in zip(first, second, strict=True))
    return max(-1.0, min(1.0, _finite(value, "Hessian correlation")))
