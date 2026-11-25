"""Direct member-resolved observables from a locally installed LHAPDF set."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from functools import cached_property
import hashlib
import importlib
import json
import math
from pathlib import Path
import platform
import re
from threading import local

from physics_agent.state.records import sha256
from .lhapdf_members import load_member, native_value
from .pdf_derived import Ensemble, MemberValues, RatioResult, _finite, ratio
from .pdf_moments import Moment, grid_x_knots, integrate_moment


_native_set_sources = local()


def _file_signature(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _set_file(lhapdf, relative_path):
    path = lhapdf.findFile(relative_path)
    if not path:
        raise FileNotFoundError(f"LHAPDF input is missing: {relative_path}")
    return Path(path).absolute()


@dataclass(frozen=True)
class _GridFile:
    path: Path
    sha256: str
    signature: tuple

    @classmethod
    def read(cls, path):
        signature = _file_signature(path)
        grid = cls(path, sha256(path), signature)
        grid.check()
        return grid

    def check(self):
        if _file_signature(self.path) != self.signature:
            raise ValueError(f"LHAPDF input changed while in use: {self.path}")

    def record(self):
        return {"path": str(self.path.resolve()), "bytes": self.signature[2], "sha256": self.sha256}

    @cached_property
    def knots(self):
        self.check()
        knots = grid_x_knots(self.path)
        self.check()
        return knots


@dataclass(frozen=True)
class PDFObservable:
    members: MemberValues
    definition: dict
    provenance: dict
    convergence: tuple[dict, ...] | None = None

    def as_dict(self):
        """Return a JSON-compatible record with the full member axis."""
        return {
            "schema_version": 1,
            "ensemble": asdict(self.members.ensemble),
            "definition": deepcopy(self.definition),
            "provenance": deepcopy(self.provenance),
            "members": self.members.as_dict(),
            "convergence": (None if self.convergence is None else
                            dict(enumerate(deepcopy(self.convergence)))),
        }


@dataclass(frozen=True)
class PDFRatio:
    numerator: PDFObservable
    denominator: PDFObservable
    ratio: RatioResult
    extreme_abs: float | None

    def as_dict(self):
        """Return raw operands, all quotients and diagnostics, including undefined slots."""
        diagnostics = asdict(self.ratio)
        del diagnostics["ensemble"], diagnostics["values"]
        finite = {i: abs(value) for i, value in self.ratio.as_dict().items() if value is not None}
        largest = max(finite.values(), default=None)
        diagnostics.update(
            complete=self.ratio.complete,
            denominator_has_both_signs=self.ratio.denominator_has_both_signs,
            max_abs_ratio=largest,
            max_abs_ratio_members=[i for i, value in finite.items() if value == largest],
            extreme_abs_threshold=self.extreme_abs,
            extreme_ratio_members=(None if self.extreme_abs is None else
                                   [i for i, value in finite.items() if value >= self.extreme_abs]),
        )
        return {
            "schema_version": 1,
            "definition": {"kind": "memberwise_ratio", "operation": "numerator / denominator"},
            "ensemble": asdict(self.ratio.ensemble),
            "numerator": self.numerator.as_dict(),
            "denominator": self.denominator.as_dict(),
            "members": self.ratio.as_dict(),
            "diagnostics": diagnostics,
        }


def divide(numerator: PDFObservable, denominator: PDFObservable, *,
           denominator_atol=0.0, denominator_rtol=0.0, extreme_abs=None):
    """Divide complete aligned observables with optional magnitude diagnostics."""
    if extreme_abs is not None:
        extreme_abs = _finite(extreme_abs, "extreme_abs")
        if extreme_abs <= 0:
            raise ValueError("extreme_abs must be positive")
    result = ratio(numerator.members, denominator.members,
                   denominator_atol=denominator_atol, denominator_rtol=denominator_rtol)
    return PDFRatio(numerator, denominator, result, extreme_abs)


class LHAPDFEnsemble:
    """A complete in-memory ensemble from LHAPDF's current local search path.

    Configure search paths before first using LHAPDF in the process. Native
    LHAPDF caches its set/config metadata. Keep input files immutable while
    using this object and start a fresh process when replacing a named set.
    """

    def __init__(self, name, *, positivity="signed", data_version=None):
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_+][A-Za-z0-9_.+-]*", name):
            raise ValueError("Supply a local LHAPDF set name")
        if positivity not in ("signed", "native"):
            raise ValueError("Positivity must be 'signed' or 'native'")
        lhapdf = importlib.import_module("lhapdf")
        info_path = _set_file(lhapdf, f"{name}/{name}.info")
        info_file = _GridFile.read(info_path)
        # LHAPDF caches PDFSet metadata per thread and does not invalidate
        # that cache when search paths change.
        sources = _native_set_sources.__dict__.setdefault("fingerprints", {})
        if name in sources and sources[name] != info_file.sha256:
            raise ValueError(f"LHAPDF metadata changed for {name}; start a fresh process")
        pdfset = lhapdf.getPDFSet(name)
        sources[name] = info_file.sha256
        set_metadata = {key: pdfset.get_entry(key) for key in pdfset.keys_local()}
        if not {"NumMembers", "ErrorType", "DataVersion"} <= set_metadata.keys():
            raise ValueError(f"LHAPDF metadata must declare NumMembers, ErrorType and DataVersion for {name}")
        error_type = native_value(pdfset, "errorType")
        count = native_value(pdfset, "size")
        release = native_value(pdfset, "dataversion")
        native_cl = native_value(pdfset, "errorConfLevel") if error_type != "replicas" else None
        if data_version is not None and (type(data_version) is not int or data_version != release):
            raise ValueError(f"DataVersion mismatch for {name}: expected {data_version}, found {release}")
        # Validate count, error representation and native CL before opening grids.
        Ensemble(name, count, error_type, native_cl)

        # A count comes exclusively from native metadata. Resolve each actual
        # member through LHAPDF, refusing fallback to a second copy of the set.
        paths = []
        for member in range(count):
            path = _set_file(lhapdf, f"{name}/{name}_{member:04d}.dat")
            if path.parent.resolve() != info_path.parent.resolve():
                raise ValueError(f"Mixed LHAPDF set installations for {name}/{member}: {path}")
            paths.append(path)

        self._pdfs, self._grids, self._metadata = [], [], []
        for member, path in enumerate(paths):
            grid = _GridFile.read(path)
            pdf, metadata = load_member(lhapdf, name, member, error_type, positivity)
            grid.check()
            self._pdfs.append(pdf)
            self._grids.append(grid)
            self._metadata.append(metadata)
        info_file.check()

        config_path = lhapdf.findFile("lhapdf.conf")
        config_file = _GridFile.read(Path(config_path)) if config_path else None
        version = lhapdf.version()
        identity_fields = {
            "name": name,
            "data_version": release,
            "lhapdf_version": version,
            "set_metadata": set_metadata,
            "set_sha256": info_file.sha256,
            "member_sha256": {i: grid.sha256 for i, grid in enumerate(self._grids)},
            "member_settings": self._metadata,
            "positivity": positivity,
        }
        digest = hashlib.sha256(json.dumps(identity_fields, sort_keys=True, allow_nan=False).encode())
        self._ensemble = Ensemble(f"lhapdf:sha256:{digest.hexdigest()}", count, error_type, native_cl)
        self._provenance = {
            **identity_fields,
            "python_version": platform.python_version(),
            "search_paths": lhapdf.paths(),
            "set_file": info_file.record(),
            "member_files": {i: grid.record() for i, grid in enumerate(self._grids)},
            "configuration_file": config_file.record() if config_file else None,
        }

    @property
    def ensemble(self):
        return self._ensemble

    @property
    def provenance(self):
        """Return the resolved native release, member files and settings."""
        return deepcopy(self._provenance)

    def member_evaluator(self, member):
        """Return the native xf callable for an explicitly identified member."""
        if type(member) is not int or not 0 <= member < self.ensemble.size:
            raise ValueError("Use an original integer member ID")
        return self._pdfs[member].xfxQ

    def point(self, coefficients: Mapping[int, float], x, Q_GeV, *,
              convention="xf", extrapolation="error"):
        """Evaluate sum_i c_i f_i or sum_i c_i x*f_i on all native members."""
        if not isinstance(coefficients, Mapping):
            raise TypeError("Supply a coefficient mapping keyed by integer PDG IDs")
        coefficients = dict(coefficients)
        if not coefficients or any(type(pid) is not int for pid in coefficients):
            raise ValueError("Supply coefficients keyed by integer PDG IDs")
        coefficients = {pid: _finite(c, f"coefficient for {pid}") for pid, c in coefficients.items()}
        if not any(coefficients.values()):
            raise ValueError("At least one flavour coefficient must be nonzero")
        x, Q_GeV = _finite(x, "x"), _finite(Q_GeV, "Q_GeV")
        if not 0 < x <= 1 or Q_GeV <= 0:
            raise ValueError("Require 0 < x <= 1 and Q_GeV > 0")
        if convention not in ("f", "xf") or extrapolation not in ("error", "native"):
            raise ValueError("Use convention 'f' or 'xf' and extrapolation 'error' or 'native'")

        values, outside = {}, []
        for pdf, metadata in zip(self._pdfs, self._metadata, strict=True):
            member = metadata["member"]
            if not set(coefficients) <= set(metadata["flavours"]):
                raise ValueError(f"Requested flavours are absent from member {member}")
            if not metadata["q_min"] <= Q_GeV <= metadata["q_max"]:
                raise ValueError(f"Q is outside member {member}'s grid; Q extrapolation is unsupported")
            if not metadata["grid_x_min"] <= x <= metadata["grid_x_max"]:
                if extrapolation != "native":
                    raise ValueError(f"x is outside member {member}'s grid; explicitly select native extrapolation")
                outside.append(member)
            value = math.fsum(c * pdf.xfxQ(pid, x, Q_GeV) for pid, c in coefficients.items())
            values[member] = value if convention == "xf" else value / x
        definition = {
            "kind": "point", "coefficients": coefficients, "convention": convention,
            "x": x, "Q_GeV": Q_GeV, "extrapolation": extrapolation,
            "x_outside_grid_members": outside,
        }
        return PDFObservable(MemberValues(self.ensemble, values), definition, deepcopy(self._provenance))

    def moment(self, definition: Moment, *, panels_per_decade=8, linear_panels=32):
        """Integrate one finite-range Mellin moment on all native members."""
        if not isinstance(definition, Moment):
            raise TypeError("Supply a Moment definition")
        definition = Moment(**asdict(definition))
        convergence = tuple(
            integrate_moment(
                pdf.xfxQ, definition, x_knots=grid.knots,
                flavours=meta["flavours"], grid_x_min=meta["grid_x_min"], grid_x_max=meta["grid_x_max"],
                q_min=meta["q_min"], q_max=meta["q_max"],
                panels_per_decade=panels_per_decade, linear_panels=linear_panels,
            )
            for pdf, grid, meta in zip(self._pdfs, self._grids, self._metadata, strict=True)
        )
        values = {i: result["value"] for i, result in enumerate(convergence)}
        record = {
            "kind": "mellin_moment", **asdict(definition),
            "numerics": {"panels_per_decade": panels_per_decade, "linear_panels": linear_panels},
        }
        return PDFObservable(MemberValues(self.ensemble, values), record, deepcopy(self._provenance), convergence)

    def luminosity(self, definition, *, normalization="dL_dM2", extrapolation="error",
                   backend="auto", epsabs=1e-10, epsrel=1e-6):
        """Integrate an explicit pp luminosity on every aligned native member."""
        from .lhapdf_luminosity import evaluate_members

        metadata = [
            {**meta, "particle": int(pdf.info().get_entry("Particle", 0))}
            for pdf, meta in zip(self._pdfs, self._metadata, strict=True)
        ]
        values, record, convergence = evaluate_members(
            definition, self._pdfs, self._grids, metadata,
            normalization=normalization, extrapolation=extrapolation,
            backend=backend, epsabs=epsabs, epsrel=epsrel,
        )
        return PDFObservable(MemberValues(self.ensemble, values), record, deepcopy(self._provenance), convergence)

    def point_ratio(self, numerator, denominator, x, Q_GeV, *, convention="xf",
                    extrapolation="error", **diagnostics):
        return divide(
            self.point(numerator, x, Q_GeV, convention=convention, extrapolation=extrapolation),
            self.point(denominator, x, Q_GeV, convention=convention, extrapolation=extrapolation),
            **diagnostics,
        )

    def moment_ratio(self, numerator: Moment, denominator: Moment, *,
                     panels_per_decade=8, linear_panels=32, **diagnostics):
        """Integrate two independent definitions, then divide corresponding members."""
        return divide(
            self.moment(numerator, panels_per_decade=panels_per_decade, linear_panels=linear_panels),
            self.moment(denominator, panels_per_decade=panels_per_decade, linear_panels=linear_panels),
            **diagnostics,
        )
