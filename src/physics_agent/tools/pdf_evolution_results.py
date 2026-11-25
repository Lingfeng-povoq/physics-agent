"""Apply native EKO operators and expose their labelled PDF snapshots."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
import json
import math

import numpy as np

from .lhapdf_derived import LHAPDFEnsemble, PDFObservable
from .lhapdf_luminosity import _NORMALIZATIONS
from .pdf_derived import Ensemble, MemberValues, _finite
from .pdf_evolution import EvolutionOperator, _card_text, _digest, _versions
from .pdf_luminosity import Luminosity, integrate_luminosity
from .pdf_moments import Moment, integrate_moment


def active_pids(nf):
    return (*range(-nf, 0), 21, *range(1, nf + 1))


@dataclass(frozen=True)
class BoundaryEnsemble:
    """Boundary XF evaluator keyed by (member, PDG ID, x) at one explicit (Q, nf)."""

    ensemble: Ensemble
    Q_GeV: float
    nf: int
    x_range: tuple
    pids: tuple
    evaluate_xf: object
    provenance: dict
    intrinsic_heavy: tuple = ()

    def __post_init__(self):
        if not isinstance(self.ensemble, Ensemble) or not callable(self.evaluate_xf):
            raise TypeError("Bind a verified ensemble and a callable boundary evaluator")
        if type(self.nf) is not int or not 3 <= self.nf <= 6 or _finite(self.Q_GeV, "boundary Q") <= 0:
            raise ValueError("Supply an explicit valid boundary Q and nf")
        lo, hi = (_finite(x, "boundary x") for x in self.x_range)
        if not 0 < lo < hi <= 1:
            raise ValueError("Invalid boundary x support")
        pids = tuple(self.pids)
        if (any(type(p) is not int or p not in (*active_pids(6), 22) for p in pids)
                or len(set(pids)) != len(pids) or not set(active_pids(self.nf)) <= set(pids)):
            raise ValueError("Provide all active PDG flavours and the gluon explicitly")
        heavy = tuple(self.intrinsic_heavy)
        if any(type(p) is not int or not 4 <= p <= self.nf for p in heavy) or len(set(heavy)) != len(heavy):
            raise ValueError("Declared intrinsic heavy flavours must be active in the boundary")
        if not isinstance(self.provenance, dict) or not self.provenance:
            raise ValueError("Supply boundary provenance")
        object.__setattr__(self, "pids", pids)
        object.__setattr__(self, "x_range", (lo, hi))
        object.__setattr__(self, "intrinsic_heavy", heavy)


def lhapdf_boundary(pdf, Q_GeV, nf, *, intrinsic_heavy=()):
    """Use a verified published LHAPDF ensemble as the actual boundary only."""
    if not isinstance(pdf, LHAPDFEnsemble):
        raise TypeError("Supply LHAPDFEnsemble")
    provenance = pdf.provenance
    settings = provenance["member_settings"]
    q = _finite(Q_GeV, "boundary Q")
    if not all(row["q_min"] <= q <= row["q_max"] for row in settings):
        raise ValueError("LHAPDF boundary Q is outside one or more members")
    available = set(settings[0]["flavours"])
    if not all(set(row["flavours"]) == available for row in settings):
        raise ValueError("Expected one common LHAPDF flavour axis across members")
    evaluators = [pdf.member_evaluator(i) for i in range(pdf.ensemble.size)]

    def evaluate(member, pid, x):
        return evaluators[member](pid, x, q)

    return BoundaryEnsemble(pdf.ensemble, q, nf,
                            (max(r["grid_x_min"] for r in settings), min(r["grid_x_max"] for r in settings)),
                            tuple(sorted(available)), evaluate, provenance, tuple(intrinsic_heavy))


@dataclass(frozen=True, eq=False)
class EvolvedEnsemble:
    ensemble: Ensemble
    x_grid: tuple
    pids: tuple
    values: dict
    integration_errors: dict
    provenance: dict
    degree: int
    log_grid: bool

    def at(self, Q_GeV, nf):
        """Select an exact solved point, including an explicit threshold side."""
        q = _finite(Q_GeV, "target Q")
        if type(nf) is not int or (q, nf) not in self.values:
            raise ValueError("No solved target with that exact Q and nf")
        return EvolvedSlice(self, q, nf)


def apply_operator(artifact, boundary, *, backward_matching=None):
    """Sample the declared initial grid and apply native ekobox to all members.

    For downward cross-threshold use, explicitly attest perturbative heavy
    flavours through backward_matching='perturbative'. Intrinsic directions
    are allowed only if the path keeps them active.
    """
    from eko import EKO, basis_rotation
    from eko.runner.commons import couplings
    from ekobox.apply import apply_grids

    if not isinstance(artifact, EvolutionOperator) or not isinstance(boundary, BoundaryEnsemble):
        raise TypeError("Supply a verified EvolutionOperator and BoundaryEnsemble")
    if backward_matching not in (None, "perturbative"):
        raise ValueError("The available backward matching assumption is perturbative")
    manifest = artifact.manifest()
    if (manifest["identity"] != artifact.identity or manifest["versions"] != _versions()):
        raise ValueError("Operator archive identity or runtime changed")
    if _digest(artifact.path) != artifact.archive_sha256 or manifest["archive_sha256"] != artifact.archive_sha256:
        raise ValueError("Operator archive checksum changed")
    pids = tuple(int(pid) for pid in basis_rotation.flavor_basis_pids)
    with EKO.read(artifact.path) as op:
        operator, theory = op.operator_card, op.theory_card
        identity = sha256(json.dumps([manifest["versions"], _card_text(theory), _card_text(operator)],
                                     sort_keys=True).encode()).hexdigest()
        if identity != artifact.identity:
            raise ValueError("Native cards do not match the operator identity")
        if tuple(operator.init) != (boundary.Q_GeV, boundary.nf):
            raise ValueError("Boundary Q and nf differ from the native initial point")
        if any(nf < boundary.nf for _, nf in operator.mugrid) and backward_matching != "perturbative":
            raise ValueError("Explicitly attest perturbative heavy input for backward cross-threshold matching")
        if any(heavy > min(nf for _, nf in operator.mugrid) for heavy in boundary.intrinsic_heavy):
            raise ValueError("Downward matching through an intrinsic heavy direction is unsupported")
        xs = tuple(float(x) for x in op.xgrid.raw)
        if xs[0] < boundary.x_range[0] or xs[-1] > boundary.x_range[1]:
            raise ValueError("Operator samples outside the boundary x support")
        n = boundary.ensemble.size
        grid = np.zeros((n, len(pids), len(xs)))
        active = set(active_pids(boundary.nf))
        for j, pid in enumerate(pids):
            if pid in boundary.pids:
                xf = np.array([[boundary.evaluate_xf(i, pid, x) for x in xs] for i in range(n)])
                if not np.isfinite(xf).all() or (pid not in active and np.any(xf != 0)):
                    raise ValueError(f"Nonfinite or unsupported inactive boundary flavour {pid}")
                grid[:, j, :] = xf / np.asarray(xs)
        values, errors = apply_grids(op, grid)
        running = couplings(theory, operator)
        records = []
        mapped, mapped_err = {}, {}
        for (q, nf), squared in zip(operator.mugrid, operator.evolgrid, strict=True):
            key = (float(q), int(nf))
            array = values[squared]
            if not np.isfinite(array).all():
                raise ValueError("Nonfinite evolved PDF")
            array.setflags(write=False)
            mapped[key] = array
            if squared in errors:
                error = errors[squared]
                if not np.isfinite(error).all():
                    raise ValueError("Nonfinite native integration error")
                error.setflags(write=False)
                mapped_err[key] = error
            records.append({"Q_GeV": float(q), "nf": int(nf), "alpha_s": float(4*math.pi*running.a_s(q*q, nf))})
        p = {
            "source_ensemble": asdict(boundary.ensemble), "boundary_provenance": boundary.provenance,
            "member_ids": list(range(n)),
            "source_Q_GeV": boundary.Q_GeV, "source_nf": boundary.nf,
            "source_alpha_s": float(4*math.pi*running.a_s(operator.mu20, boundary.nf)),
            "source_intrinsic_heavy": boundary.intrinsic_heavy, "backward_assumption": backward_matching,
            "boundary_grid_sha256": sha256(grid.astype("<f8").tobytes()).hexdigest(),
            "operator": manifest, "operator_path": str(artifact.path), "targets": records,
            "pdf_values": "f on native x nodes; evaluators return xf",
            "pid_basis": "EKO-native PDG flavour basis", "pids": pids,
        }
        token = sha256(json.dumps([p["source_ensemble"], p["boundary_grid_sha256"],
                                  artifact.identity, artifact.archive_sha256, boundary.intrinsic_heavy,
                                  backward_matching], sort_keys=True).encode()).hexdigest()
        source = boundary.ensemble
        return EvolvedEnsemble(Ensemble("eko:" + token, n, source.error_type, source.native_confidence_level),
                               xs, pids, mapped, mapped_err, p, op.operator_card.configs.interpolation_polynomial_degree,
                               op.operator_card.configs.interpolation_is_log)


class EvolvedSlice:
    """View of an evolved ensemble at a single solved Q and active nf."""

    def __init__(self, result, q, nf):
        from eko.interpolation import InterpolatorDispatcher, XGrid

        self.result, self.Q_GeV, self.nf = result, q, nf
        self.ensemble = result.ensemble
        self.flavours = active_pids(nf)
        self._data = result.values[q, nf]
        self._columns = {pid: j for j, pid in enumerate(result.pids)}
        self._nodes = {x: i for i, x in enumerate(result.x_grid)}
        self._matrix = InterpolatorDispatcher(XGrid(result.x_grid, log=result.log_grid), result.degree, mode_N=False)

    @lru_cache(maxsize=4096)
    def _row(self, x):
        x = _finite(x, "x")
        if not self.result.x_grid[0] <= x <= self.result.x_grid[-1]:
            raise ValueError("Evolved x is outside the solved grid")
        if x in self._nodes:
            # Reading a stored node is exact. Evaluating its polynomial
            # in a narrow log-x interval can lose precision by cancellation.
            row = np.zeros(len(self._nodes))
            row[self._nodes[x]] = 1.0
            return row
        return self._matrix.get_interpolation([x])[0]

    def xfxQ(self, member, pid, x, Q_GeV):
        if Q_GeV != self.Q_GeV or type(pid) is not int or pid not in self.flavours:
            raise ValueError("Use the solved Q and an active PDG flavour")
        if type(member) is not int or not 0 <= member < self.ensemble.size:
            raise ValueError("Use an original integer member ID")
        return float(x * (self._data[member, self._columns[pid]] @ self._row(x)))

    def boundary(self):
        """Reuse the active evolved snapshot as another explicitly selected boundary."""
        def evaluate(member, pid, x):
            return self.xfxQ(member, pid, x, self.Q_GeV)

        return BoundaryEnsemble(self.ensemble, self.Q_GeV, self.nf,
                                (self.result.x_grid[0], self.result.x_grid[-1]), self.flavours,
                                evaluate, self.result.provenance, self.result.provenance["source_intrinsic_heavy"])

    def _observable(self, values, definition, convergence=None):
        return PDFObservable(MemberValues(self.ensemble, dict(enumerate(values))),
                             {**definition, "Q_GeV": self.Q_GeV, "nf": self.nf, "backend": "EKO"},
                             self.result.provenance, convergence)

    def point(self, coefficients, x, *, convention="xf"):
        if not isinstance(coefficients, Mapping) or not coefficients or convention not in ("f", "xf"):
            raise ValueError("Supply explicit coefficients and an f or xf convention")
        if any(type(p) is not int or p not in self.flavours for p in coefficients):
            raise ValueError("Use explicit active PDG flavours")
        weights = np.array([_finite(v, "coefficient") for v in coefficients.values()])
        row = self._row(x)
        columns = [self._columns[pid] for pid in coefficients]
        values = (self._data[:, columns] @ row) @ weights
        if convention == "xf":
            values *= x
        return self._observable(values, {"kind": "point", "x": x, "coefficients": dict(coefficients),
                                         "convention": convention})

    def moment(self, definition, **numerics):
        if not isinstance(definition, Moment) or definition.Q_GeV != self.Q_GeV:
            raise ValueError("Specify a Moment at the solved Q")
        grid = self.result.x_grid
        if definition.x_min < grid[0] or definition.x_max > grid[-1]:
            raise ValueError("Moment interval extends outside the evolved grid")
        results = tuple(
            integrate_moment(lambda p, x, q: self.xfxQ(i, p, x, q), definition, x_knots=grid,
                             grid_x_min=grid[0], grid_x_max=grid[-1], q_min=self.Q_GeV,
                             q_max=self.Q_GeV, flavours=self.flavours, **numerics)
            for i in range(self.ensemble.size)
        )
        return self._observable([r["value"] for r in results], {"kind": "mellin_moment", **asdict(definition)},
                                results)

    def luminosity(self, definition, *, normalization="dL_dM2", **quadrature):
        if not isinstance(definition, Luminosity) or definition.Q_GeV != self.Q_GeV:
            raise ValueError("Specify a Luminosity at the solved Q")
        if normalization not in _NORMALIZATIONS:
            raise ValueError("Unknown luminosity normalization")
        if any(p not in self.flavours for a, b, c in definition.pairs if c for p in (a, b)):
            raise ValueError("Luminosity requires active PDG flavours")
        bounds = definition.rapidity_bounds
        if bounds is not None:
            for y in bounds:
                for x in definition.fractions(y):
                    self._row(x)
        results = tuple(
            integrate_luminosity(definition, lambda p, x, q: self.xfxQ(i, p, x, q),
                                 x_knots=self.result.x_grid, **quadrature)
            for i in range(self.ensemble.size)
        )
        key, unit = _NORMALIZATIONS[normalization]
        return self._observable([r[key] for r in results],
                                {"kind": "parton_luminosity", **asdict(definition), "unit": unit,
                                 "normalization": normalization}, results)
