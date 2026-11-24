"""Finite-range Mellin moments using an existing xf evaluator.

M^(n) = integral dx x^(n-1) sum_i c_i f_i(x,Q).
The evaluator returns x*f, so the dx integrand has weight x^(n-2).
No PDF interpolation, evolution, fitted normalization or extrapolation model
is implemented here. Grid knots and native extrapolation belong to the provider.
"""

from dataclasses import dataclass
import math


_GAUSS4 = ((0.3399810435848563, 0.6521451548625461),
           (0.8611363115940526, 0.3478548451374538))
_GAUSS8 = ((0.1834346424956498, 0.3626837833783620),
           (0.5255324099163290, 0.3137066458778873),
           (0.7966664774136267, 0.2223810344533745),
           (0.9602898564975363, 0.1012285362903763))


@dataclass(frozen=True)
class Moment:
    coefficients: dict[int, float]
    order: float
    Q_GeV: float
    x_min: float
    x_max: float
    extrapolation: str = "error"
    cutoffs: tuple[float, ...] = ()

    def __post_init__(self):
        numeric = (self.order, self.Q_GeV, self.x_min, self.x_max, *self.cutoffs)
        if not all(type(v) in (int, float) and math.isfinite(v) for v in numeric):
            raise ValueError("Moment parameters must be finite numbers")
        if not 0 < self.x_min < self.x_max <= 1 or self.Q_GeV <= 0:
            raise ValueError("Require 0 < x_min < x_max <= 1 and Q_GeV > 0")
        if not self.coefficients or not all(type(k) is int and type(v) in (int, float)
                and math.isfinite(v) for k, v in self.coefficients.items()):
            raise ValueError("Supply finite flavour coefficients keyed by integer PDG IDs")
        if not any(self.coefficients.values()):
            raise ValueError("At least one flavour coefficient must be nonzero")
        if self.extrapolation not in ("error", "native"):
            raise ValueError("Extrapolation must be 'error' or explicitly 'native'")
        if len(set(self.cutoffs)) != len(self.cutoffs) or not all(
                self.x_min < c < self.x_max for c in self.cutoffs):
            raise ValueError("Cutoffs must be distinct and inside the requested interval")


def _gauss(function, a, b, rule):
    middle, half = (a+b)/2, (b-a)/2
    return half * math.fsum(w * (function(middle-half*x) + function(middle+half*x))
                           for x, w in rule)


def _simpson(function, a, b, panels):
    h = (b-a)/panels
    return h/3 * math.fsum([function(a), function(b)] + [
        (4 if j % 2 else 2) * function(a+j*h) for j in range(1, panels)])


def grid_x_knots(path):
    """Read actual x nodes from every subgrid of a standard LHAPDF lhagrid1 file."""
    knots = set()
    with open(path) as source:
        for line in source:
            if line.strip() == "---":
                break
        else:
            raise ValueError(f"Missing LHAPDF grid delimiter: {path}")
        while True:
            line = source.readline()
            if not line:
                break
            if not line.strip():
                continue
            xs = [float(v) for v in line.split()]
            qs = [float(v) for v in source.readline().split()]
            pids = [int(v) for v in source.readline().split()]
            if (len(xs) < 2 or len(qs) < 2 or not pids or
                    not all(math.isfinite(v) and 0 < v <= 1 for v in xs) or
                    not all(b > a for a, b in zip(xs, xs[1:])) or
                    not all(math.isfinite(v) and v > 0 for v in qs) or
                    not all(b > a for a, b in zip(qs, qs[1:]))):
                raise ValueError(f"Invalid LHAPDF subgrid header: {path}")
            knots.update(xs)
            for _ in range(len(xs)*len(qs)):
                line = source.readline()
                if not line or line.strip() == "---":
                    raise ValueError(f"Truncated LHAPDF subgrid: {path}")
            if source.readline().strip() != "---":
                raise ValueError(f"Missing LHAPDF subgrid terminator: {path}")
    if not knots:
        raise ValueError(f"Empty LHAPDF grid: {path}")
    return tuple(sorted(knots))


def integrate_moment(xf, moment, *, x_knots, grid_x_min, grid_x_max,
                     q_min, q_max, flavours, panels_per_decade=8, linear_panels=32):
    """Evaluate one member, retaining signed values and numerical diagnostics.

    xf(pid,x,Q) must be the provider's native x*f value. Gauss 8/4 rules in
    log(x) and Simpson integration in x share that same evaluator. Their
    agreement tests quadrature, not the provider's physical accuracy.
    """
    if not isinstance(moment, Moment):
        raise TypeError("moment must be a Moment")
    if (type(panels_per_decade) is not int or not 1 <= panels_per_decade <= 1000 or
            type(linear_panels) is not int or not 2 <= linear_panels <= 4096 or linear_panels % 2):
        raise ValueError("Use 1..1000 log panels/decade and an even 2..4096 Simpson panel count")
    if not all(math.isfinite(v) for v in (grid_x_min, grid_x_max, q_min, q_max)):
        raise ValueError("Provider bounds must be finite")
    if not 0 < grid_x_min < grid_x_max <= 1 or not 0 < q_min <= q_max:
        raise ValueError("Invalid provider bounds")
    if not q_min <= moment.Q_GeV <= q_max:
        raise ValueError("Q is outside the provider's range; this tool does not extrapolate Q")
    if not set(moment.coefficients) <= set(flavours):
        raise ValueError("Requested flavours are absent from this PDF")
    outside = moment.x_min < grid_x_min or moment.x_max > grid_x_max
    if outside and moment.extrapolation != "native":
        raise ValueError("Requested x interval exceeds the grid; explicitly select native extrapolation")
    x_knots = tuple(x_knots)
    if len(x_knots) < 2 or not all(math.isfinite(v) and 0 < v <= 1 for v in x_knots):
        raise ValueError("Supply the evaluator's actual finite positive grid knots")
    if not all(b > a for a, b in zip(x_knots, x_knots[1:])):
        raise ValueError("Grid knots must increase strictly")
    # Metadata and printed endpoint nodes can differ slightly. Snap to native
    # nodes when identifying the interpolation boundary, without changing the
    # requested physical integration interval.
    grid_lo, grid_hi = x_knots[0], x_knots[-1]
    if not (math.isclose(grid_lo, grid_x_min, rel_tol=1e-6, abs_tol=0) and
            math.isclose(grid_hi, grid_x_max, rel_tol=1e-6, abs_tol=0)):
        raise ValueError("Grid knots disagree with provider bounds")
    points = {moment.x_min, moment.x_max, *moment.cutoffs}
    points.update(x for x in x_knots if moment.x_min < x < moment.x_max)
    count = max(1, math.ceil(panels_per_decade * math.log10(moment.x_max/moment.x_min)))
    points.update(math.exp(math.log(moment.x_min) + j/count *
                           math.log(moment.x_max/moment.x_min)) for j in range(1, count))
    points = sorted(points)
    evaluations = 0

    def weighted(x):
        nonlocal evaluations
        values = [coefficient * float(xf(pid, x, moment.Q_GeV))
                  for pid, coefficient in moment.coefficients.items()]
        evaluations += len(values)
        value = x ** (moment.order-2) * math.fsum(values)
        if not all(map(math.isfinite, values)) or not math.isfinite(value):
            raise ValueError("Non-finite PDF value or weighted integrand")
        return value

    def log_integrand(t):
        x = math.exp(t)
        return x * weighted(x)

    parts = []
    for a, b in zip(points, points[1:]):
        fine = _gauss(log_integrand, math.log(a), math.log(b), _GAUSS8)
        coarse = _gauss(log_integrand, math.log(a), math.log(b), _GAUSS4)
        linear = _simpson(weighted, a, b, linear_panels)
        parts.append((a, b, fine, coarse, linear))
    main = math.fsum(p[2] for p in parts)
    coarse = math.fsum(p[3] for p in parts)
    linear = math.fsum(p[4] for p in parts)
    below = math.fsum(p[2] for p in parts if p[1] <= grid_lo)
    above = math.fsum(p[2] for p in parts if p[0] >= grid_hi)
    inside = math.fsum(p[2] for p in parts if p[0] >= grid_lo and p[1] <= grid_hi)
    result = {"value": main, "gauss4": coarse, "linear_simpson": linear,
              "gauss4_shift": coarse-main, "linear_shift": linear-main,
              "in_grid": inside, "below_grid": below, "above_grid": above,
              "outside_grid": below+above,
              "quadrature_error_estimate": max(abs(coarse-main), abs(linear-main)),
              "segment_absolute_error_sum": math.fsum(max(abs(p[3]-p[2]), abs(p[4]-p[2])) for p in parts),
              "segments": len(parts), "evaluations": evaluations,
              "cutoff_values": {str(c): math.fsum(p[2] for p in parts if p[0] >= c)
                                for c in moment.cutoffs}}
    if not all(math.isfinite(v) for v in result.values() if isinstance(v, (int, float))):
        raise ValueError("Non-finite moment result")
    if not math.isclose(main, inside+below+above, rel_tol=1e-12, abs_tol=1e-15):
        raise ValueError("Integration domains do not close")
    return result
