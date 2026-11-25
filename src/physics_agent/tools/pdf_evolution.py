"""PDF evolution with native EKO cards, labelled ensembles and checked reuse."""

from dataclasses import dataclass
from hashlib import sha256 as hash_bytes
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import tempfile


def _card_text(card):
    import yaml

    return yaml.safe_dump(card.raw, sort_keys=True)


def _versions():
    return {package: metadata.version(package)
            for package in ("eko", "numpy", "scipy", "numba", "llvmlite")}


def _validate_cards(theory, operator):
    from eko.io.runcards import OperatorCard, TheoryCard
    from eko.matchings import nf_default
    from eko.runner.commons import atlas

    if not isinstance(theory, TheoryCard) or not isinstance(operator, OperatorCard):
        raise TypeError("Supply native EKO TheoryCard and OperatorCard")
    cfg = operator.configs
    if theory.order[1] or cfg.polarized or cfg.time_like:
        raise ValueError("Select nonpolarized spacelike pure QCD")
    if theory.order[0] not in (1, 2, 3) or tuple(theory.matching_order) != (theory.order[0] - 1, 0):
        raise ValueError("Use LO through NNLO QCD with the corresponding native matching order")
    if theory.xif != 1 or cfg.scvar_method is not None:
        raise ValueError("This interface requires equal renormalization and factorization scales")
    if operator.debug.skip_singlet or operator.debug.skip_non_singlet or cfg.ev_op_iterations < 1:
        raise ValueError("Use a complete operator and positive iteration count")
    if cfg.n_integration_cores < 1:
        raise ValueError("Specify a positive native integration worker count")
    xs = operator.xgrid.raw
    if (len(xs) <= cfg.interpolation_polynomial_degree or cfg.interpolation_polynomial_degree < 1
            or not all(0 < x <= 1 for x in xs) or xs[-1] != 1 or
            not all(y > x for x, y in zip(xs, xs[1:]))):
        raise ValueError("Supply strictly ordered positive x nodes through 1 and a supported polynomial degree")
    points = [tuple(p) for p in operator.mugrid]
    if not points or len(set(points)) != len(points):
        raise ValueError("Supply distinct target (Q, nf) points")
    all_points = [operator.init, theory.couplings.ref, *points]
    for q, nf in all_points:
        if not math.isfinite(q) or q <= 0 or not math.isfinite(q*q) or type(nf) is not int or not 3 <= nf <= 6:
            raise ValueError("Each point requires a positive scale and an explicit integer nf in 3..6")
    landscape = atlas(theory, operator)
    walls = landscape.walls[1:-1]
    if any(math.isnan(w) or w < 0 for w in walls) or any(a > b for a, b in zip(walls, walls[1:])):
        raise ValueError("Matching thresholds must be ordered")
    for q, nf in all_points:
        default = nf_default(q*q, landscape)
        # Exact-threshold endpoints can name either side. Use a tight roundoff
        # check since the native card and atlas square their scales separately.
        sides = {default}
        for i, wall in enumerate(walls):
            if 0 < wall < math.inf and math.isclose(q*q, wall, rel_tol=2e-14):
                sides.update((3+i, 4+i))
        if nf not in sides:
            raise ValueError(f"nf={nf} at Q={q} is inconsistent with the matching thresholds")
    if any(nf < operator.init[1] for _, nf in points):
        if cfg.inversion_method is None or cfg.inversion_method.value not in ("exact", "expanded"):
            raise ValueError("Choose exact or expanded inversion explicitly for downward matching")
    return walls


def _digest(path):
    from physics_agent.state.records import sha256

    return sha256(path)


@dataclass(frozen=True)
class EvolutionOperator:
    path: Path
    identity: str
    archive_sha256: str
    reused: bool

    def manifest(self):
        return json.loads(self.path.with_name("manifest.json").read_text())


def prepare_operator(theory, operator, cache):
    """Solve with EKO or verify the exact archived operator before reusing it."""
    import fcntl
    from eko import EKO
    from eko.runner.managed import solve

    walls = _validate_cards(theory, operator)
    theory_text, operator_text = _card_text(theory), _card_text(operator)
    versions = _versions()
    identity = hash_bytes(json.dumps([versions, theory_text, operator_text], sort_keys=True).encode()).hexdigest()
    cache = Path(cache).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / identity
    with (cache / (identity + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        reused = dest.exists()
        if not reused:
            # A complete directory becomes visible only after the solver and
            # manifest have both finished. Failed operators never become hits.
            with tempfile.TemporaryDirectory(prefix=".eko-", dir=cache) as temporary:
                staged = Path(temporary) / "ready"
                staged.mkdir()
                path = staged / "operator.tar"
                solve(theory, operator, path)
                _verify_native_cards(EKO, path, theory_text, operator_text)
                (staged / "theory.yaml").write_text(theory_text)
                (staged / "operator.yaml").write_text(operator_text)
                manifest = {
                    "schema_version": 1, "identity": identity, "versions": versions,
                    "archive_sha256": _digest(path), "archive_bytes": path.stat().st_size,
                    "theory_card_sha256": _digest(staged / "theory.yaml"),
                    "operator_card_sha256": _digest(staged / "operator.yaml"),
                    "matching_Q_GeV": [math.sqrt(w) if math.isfinite(w) else "disabled" for w in walls],
                    "scheme": "FFNS" if all(w in (0, math.inf) for w in walls) else "VFNS",
                    "factorization_scheme": "MSbar",
                }
                (staged / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
                os.rename(staged, dest)
        path = dest / "operator.tar"
        result = EvolutionOperator(path, identity, _digest(path), reused)
        manifest = result.manifest()
        if (manifest["identity"] != identity or manifest["versions"] != versions
                or manifest["archive_sha256"] != result.archive_sha256
                or (dest / "theory.yaml").read_text() != theory_text
                or (dest / "operator.yaml").read_text() != operator_text):
            raise ValueError("Operator cache content or settings differ from the declared identity")
        if reused:
            _verify_native_cards(EKO, path, theory_text, operator_text)
        return result


def _verify_native_cards(eko_class, path, theory_text, operator_text):
    with eko_class.read(path) as stored:
        if (_card_text(stored.theory_card) != theory_text or
                _card_text(stored.operator_card) != operator_text):
            raise ValueError("The native EKO archive contains different cards")
        if set(stored.evolgrid) != set(stored.operator_card.evolgrid):
            raise ValueError("The native EKO archive is missing declared evolution points")
