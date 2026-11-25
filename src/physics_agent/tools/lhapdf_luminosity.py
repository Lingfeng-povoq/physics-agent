"""Bind the pp luminosity integrator to checked native LHAPDF members."""

from dataclasses import asdict
import math

from .lhapdf_members import native_value
from .pdf_luminosity import Luminosity, integrate_luminosity, integrate_product, qqbar_pairs, symmetric_pair


_NORMALIZATIONS = {
    "dL_dM2": ("dL_dM2_GeV_minus2", "GeV^-2"),
    "dL_dM": ("dL_dM_GeV_minus1", "GeV^-1"),
    "dL_dtau": ("dL_dtau", "1"),
}
_VALIDPHYS_VERSIONS = {"4.1.6"}


def _validphys_route(definition, bounds, backend):
    # The inspected upstream channels use Q=M and the one-dimensional
    # provider covers full phase space or symmetric rapidity cuts.
    if (backend == "lhapdf" or bounds is None or bounds[0] != -bounds[1] or
            definition.Q_GeV != definition.mass_GeV):
        return None
    try:
        from validphys import __version__ as version
        from validphys.gridvalues import evaluate_luminosity, QUARK_COMBINATIONS, QUARK_FLAVOURS
    except ImportError:
        return None
    if version not in _VALIDPHYS_VERSIONS:
        return None

    quarks = QUARK_FLAVOURS
    channels = {
        "gg": symmetric_pair(21, 21),
        "gp": symmetric_pair(21, 22),
        "pp": symmetric_pair(22, 22),
        "gq": tuple(pair for pid in quarks for pair in symmetric_pair(21, pid)),
        "qqbar": qqbar_pairs(tuple(pid for pid in quarks if pid > 0)),
        "qq": tuple((i, j, 1.0) for i in quarks for j in quarks),
        "zlum1": qqbar_pairs((1, 2)),
        "wlum1": (*symmetric_pair(2, -1), *symmetric_pair(1, -2)),
        **{key: symmetric_pair(*pids) for key, pids in QUARK_COMBINATIONS.items()},
    }
    requested = {pair for pair in definition.pairs if pair[2] != 0}
    for channel, pairs in channels.items():
        if requested == set(pairs):
            return evaluate_luminosity, channel, version
    return None


class _ValidphysMember:
    """Supply the evaluator with the same positivity-controlled member as LHAPDF."""

    def __init__(self, pdf):
        self.pdf = pdf
        self.member = native_value(pdf, "memberID")

    def xfxQ(self, x, Q, member, pid):
        if member != self.member:
            raise ValueError("validphys requested a different member")
        return self.pdf.xfxQ(pid, x, Q)


def _check_domain(definition, metadata, extrapolation):
    if metadata["particle"] != 2212:
        raise ValueError(f'Expected a proton PDF for member {metadata["member"]}')
    pids = {pid for i, j, weight in definition.pairs if weight for pid in (i, j)}
    absent = pids - set(metadata["flavours"])
    if absent:
        raise ValueError(f'Missing PDG IDs {sorted(absent)} for member {metadata["member"]}')
    if not metadata["q_min"] <= definition.Q_GeV <= metadata["q_max"]:
        raise ValueError(f'Q is outside member {metadata["member"]}\'s grid; Q extrapolation is unsupported')
    bounds = definition.rapidity_bounds
    if bounds is None:
        return None, []
    lo, hi = (definition.fractions(y) for y in bounds)
    beam_ranges = {"beam_1": (lo[0], hi[0]), "beam_2": (hi[1], lo[1])}
    outside = []
    for beam, (x_min, x_max) in beam_ranges.items():
        if not 0 < x_min <= x_max <= 1:
            raise ValueError(f"Physical fractions for {beam} are outside the representable x domain")
        if x_min < metadata["grid_x_min"] or x_max > metadata["grid_x_max"]:
            if extrapolation != "native":
                raise ValueError(
                    f'{beam} range {(x_min, x_max)} exceeds member {metadata["member"]}\'s x grid. '
                    "Explicitly select native x extrapolation to evaluate the full range."
                )
            outside.append(beam)
    return beam_ranges, outside


def evaluate_members(definition, pdfs, grids, metadata, *, normalization, extrapolation,
                     backend, epsabs, epsrel):
    if not isinstance(definition, Luminosity):
        raise TypeError("Supply a Luminosity definition")
    if normalization not in _NORMALIZATIONS:
        raise ValueError(f"Choose normalization from {', '.join(_NORMALIZATIONS)}")
    if extrapolation not in ("error", "native"):
        raise ValueError("Extrapolation must be 'error' or explicitly 'native'")
    if backend not in ("auto", "lhapdf", "validphys"):
        raise ValueError("Backend must be 'auto', 'lhapdf' or 'validphys'")
    # Check both beam endpoints for every member before evaluating any PDF.
    domains = [_check_domain(definition, meta, extrapolation) for meta in metadata]
    bounds = definition.rapidity_bounds
    route = _validphys_route(definition, bounds, backend)
    if route is None and backend == "validphys":
        raise ValueError("No matching audited validphys channel, scale and rapidity domain")
    selected, units = _NORMALIZATIONS[normalization]
    mass, energy = definition.mass_GeV, definition.sqrts_GeV
    m2, s = mass * mass, energy * energy
    factor = {"dL_dM2": 1 / m2, "dL_dM": 2 / mass, "dL_dtau": s / m2}[normalization]
    values, convergence = {}, []
    for pdf, grid, meta, (beam_ranges, outside) in zip(pdfs, grids, metadata, domains, strict=True):
        member = meta["member"]
        quadrature = {"x_knots": grid.knots if bounds is not None else (),
                      "epsabs": epsabs, "epsrel": epsrel}
        if route is None:
            result = integrate_luminosity(definition, pdf.xfxQ, **quadrature)
        else:
            native, channel, _ = route
            member_view = _ValidphysMember(pdf)

            def product(x1, x2):
                return m2 * native(member_view, member, s, mass, x1, x2, channel)

            result = integrate_product(definition, product, **quadrature)
        normalized_error = result["xf_product_error_estimate"] * factor if bounds is not None else 0.0
        if not math.isfinite(normalized_error) or not math.isfinite(result[selected]):
            raise ValueError(f"Luminosity normalization exceeds floating point range for member {member}")
        values[member] = result[selected]
        convergence.append({
            **result, "normalized_absolute_error_estimate": normalized_error,
            "beam_x_ranges": beam_ranges, "x_outside_grid_beams": outside,
        })
    record = {
        "kind": "parton_luminosity", **asdict(definition), "beam_pdg_ids": (2212, 2212),
        "member_pairing": "same member in both beams",
        "normalization": normalization, "units": units, "effective_rapidity_bounds": bounds,
        "extrapolation": extrapolation, "x_outside_grid_members": [
            meta["member"] for meta, (_, outside) in zip(metadata, domains, strict=True) if outside
        ],
        "negative_members": [i for i, value in values.items() if value < 0],
        "zero_members": [i for i, value in values.items() if value == 0],
        "backend_requested": backend, "backend": "validphys" if route else "lhapdf",
        "validphys_channel": route[1] if route else None,
        "validphys_version": route[2] if route else None,
        "quadrature": "SciPy QUADPACK in rapidity with both beams' grid knots",
        "quadrature_tolerances": {"epsabs": epsabs, "epsrel": epsrel},
    }
    return values, record, tuple(convergence)
