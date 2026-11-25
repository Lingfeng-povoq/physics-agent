"""Ordered pp parton luminosities in GeV; native PDF interpolation stays external."""

from dataclasses import dataclass
import math
from numbers import Real
import warnings


def _real(value, label):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{label} must be a finite real number")
    return value


def symmetric_pair(i, j):
    """Both beam assignments, counted once when i == j."""
    return ((i, j, 1.0),) if i == j else ((i, j, 1.0), (j, i, 1.0))


def qqbar_pairs(flavours):
    """Same-flavour q qbar with both orders; explicit positive quark PDG IDs."""
    flavours = tuple(flavours)
    if not flavours or any(type(i) is not int or not 1 <= i <= 6 for i in flavours):
        raise ValueError("Supply positive quark PDG IDs 1..6")
    if len(set(flavours)) != len(flavours):
        raise ValueError("Duplicate quark flavour")
    return tuple(p for i in flavours for p in symmetric_pair(i, -i))


@dataclass(frozen=True)
class Luminosity:
    """Weighted, explicitly ordered parton pairs (i, j, coefficient).

    Beams are identical protons evaluated with one PDF member. y refers to
    beam 1, with x1=(M/sqrt(s))*exp(y). No implicit symmetrisation or weights.
    Q defaults to M. Rapidity cuts intersect physical phase space only.
    """

    sqrts_GeV: float
    mass_GeV: float
    pairs: tuple[tuple[int, int, float], ...]
    Q_GeV: float | None = None
    y_min: float | None = None
    y_max: float | None = None

    def __post_init__(self):
        e, m = _real(self.sqrts_GeV, "sqrts"), _real(self.mass_GeV, "mass")
        q = m if self.Q_GeV is None else _real(self.Q_GeV, "Q")
        if not 0 < m <= e or q <= 0 or not 0 < m*m < math.inf or not 0 < e*e < math.inf:
            raise ValueError("Require finite positive squared scales, 0 < M <= sqrt(s), Q > 0")
        lo = None if self.y_min is None else _real(self.y_min, "y_min")
        hi = None if self.y_max is None else _real(self.y_max, "y_max")
        if lo is not None and hi is not None and lo > hi:
            raise ValueError("Rapidity bounds are reversed")
        pairs, seen = [], set()
        for i, j, w in self.pairs:
            if type(i) is not int or type(j) is not int or not i or not j:
                raise ValueError("Partons must be explicit nonzero integer PDG IDs")
            if (i, j) in seen:
                raise ValueError("Duplicate ordered channel")
            seen.add((i, j))
            pairs.append((i, j, _real(w, "pair weight")))
        if not pairs or not any(w for i, j, w in pairs):
            raise ValueError("Require at least one nonzero channel weight")
        for key, value in (("sqrts_GeV", e), ("mass_GeV", m), ("Q_GeV", q),
                           ("y_min", lo), ("y_max", hi), ("pairs", tuple(pairs))):
            object.__setattr__(self, key, value)

    @property
    def Y(self):
        return math.log(self.sqrts_GeV / self.mass_GeV)

    @property
    def rapidity_bounds(self):
        lo = max(-self.Y, self.y_min) if self.y_min is not None else -self.Y
        hi = min(self.Y, self.y_max) if self.y_max is not None else self.Y
        return (lo, hi) if lo < hi else None

    def fractions(self, y):
        y = _real(y, "rapidity")
        if not -self.Y <= y <= self.Y:
            raise ValueError("Rapidity is outside physical phase space")
        return math.exp(y-self.Y), math.exp(-y-self.Y)

    def xf_product(self, xfxQ, x1, x2):
        """Dimensionless sum w*(x1 f_i)*(x2 f_j) for a single native member."""
        a = {i: xfxQ(i, x1, self.Q_GeV) for i in {i for i, j, w in self.pairs if w}}
        b = {j: xfxQ(j, x2, self.Q_GeV) for j in {j for i, j, w in self.pairs if w}}
        return _real(math.fsum(w*a[i]*b[j] for i, j, w in self.pairs if w), "xf product")


def integrate_product(definition, product, *, x_knots=(), epsabs=1e-10, epsrel=1e-6):
    """Integrate a matching dimensionless xf-product callback in rapidity.

    The callback takes x1,x2. Tolerances and the error estimate refer to the
    integral BEFORE dividing by M^2. The provider must independently verify
    PDF support, scale, channels, positivity and extrapolation. Grid knots
    from both beams may be supplied to split the adaptive quadrature.
    """
    from scipy.integrate import IntegrationWarning, quad

    if not isinstance(definition, Luminosity):
        raise TypeError("Supply a Luminosity definition")
    epsabs, epsrel = _real(epsabs, "epsabs"), _real(epsrel, "epsrel")
    if epsabs <= 0 or epsrel <= 0:
        raise ValueError("Require positive absolute and relative tolerances")
    knots = tuple(_real(x, "x knot") for x in x_knots)
    if any(not 0 < x <= 1 for x in knots):
        raise ValueError("Require 0 < x knot <= 1")
    bounds = definition.rapidity_bounds
    points = []
    if bounds is None:
        value, error = 0.0, 0.0
    else:
        lo, hi = bounds
        points = sorted({y for x in knots for y in (math.log(x)+definition.Y,
                        -math.log(x)-definition.Y) if lo < y < hi})
        def integrand(y):
            return _real(product(*definition.fractions(y)), "xf product")
        with warnings.catch_warnings():
            warnings.simplefilter("error", IntegrationWarning)
            value, error = quad(integrand, lo, hi, points=points or None,
                                epsabs=epsabs, epsrel=epsrel, limit=max(100, 2*len(points)+50))
        if not math.isfinite(value) or not math.isfinite(error):
            raise ValueError("Nonfinite quadrature result")
        if error > max(epsabs, epsrel*abs(value)):
            raise ValueError("Quadrature error estimate exceeds requested tolerance")
    m, e = definition.mass_GeV, definition.sqrts_GeV
    return {"dL_dM2_GeV_minus2": value/(m*m), "dL_dM_GeV_minus1": 2*value/m,
            "dL_dtau": value*(e/m)**2, "xf_product_integral": value,
            "xf_product_error_estimate": error, "epsabs": epsabs, "epsrel": epsrel,
            "rapidity_bounds": bounds, "internal_breakpoints": len(points)}


def integrate_luminosity(definition, xfxQ, **quadrature):
    """Use a native member's xfxQ(pid,x,Q); no PDF model is implemented here."""
    return integrate_product(definition, lambda a, b: definition.xf_product(xfxQ, a, b), **quadrature)
