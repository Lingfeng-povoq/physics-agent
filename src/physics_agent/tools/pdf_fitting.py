"""Recorded, offline entry points for native NNPDF fits (NNPDF 4.1.6)."""

from dataclasses import dataclass, field
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess

from physics_agent.state.records import now, sha256, write_json


def _launch(argv, *, cwd, env, log):
    with log.open("xb") as output:
        return subprocess.run(argv, cwd=cwd, env=env, stdout=output,
                              stderr=subprocess.STDOUT, check=False).returncode


@dataclass(frozen=True)
class NativeFit:
    """Use a private run directory with an immutable native runcard.

    A launcher with the same signature as `_launch` can enforce site resource limits.
    Each stage owns its output. An interrupted or failed stage retains its evidence.
    """

    root: Path
    env: dict = field(default_factory=lambda: os.environ.copy(), repr=False)
    launcher: object = field(default=_launch, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "root", Path(self.root).resolve())

    @classmethod
    def create(cls, root, runcard, fit_name, **execution):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", fit_name):
            raise ValueError("invalid native fit name")
        source = Path(runcard).resolve(strict=True)
        card = source.read_bytes()
        run = cls(root, **execution)
        run.root.mkdir()
        run.card.write_bytes(card)
        write_json(run.root / "fit.json", {
            "fit_name": fit_name, "card_source": str(source),
            "card_sha256": sha256(run.card), "created": now(),
        })
        return run

    @property
    def card(self):
        return self.root / "runcard.yml"

    @property
    def output(self):
        fit_name = json.loads((self.root / "fit.json").read_text())["fit_name"]
        return self.root / fit_name

    def _record(self, stage):
        return self.root / f"{stage}.json"

    def _require(self, *stages):
        for stage in stages:
            path = self._record(stage)
            if not path.is_file() or json.loads(path.read_text())["status"] != "completed":
                raise RuntimeError(f"stage {stage} must complete first")

    def _run(self, stage, argv, outputs, *, requires=(), verify_absent=(), exportgrids=None):
        record = self._record(stage)
        log = record.with_suffix(".log")
        with (self.root / ".stage.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("another native stage is running") from exc
            self._require(*requires)
            original = json.loads((self.root / "fit.json").read_text())
            if sha256(self.card) != original["card_sha256"]:
                raise RuntimeError("frozen runcard changed")
            if record.exists() or log.exists() or any(path.exists() for path in verify_absent):
                raise FileExistsError(f"preserved native attempt: {stage}")
            if exportgrids is not None:
                native_inputs = set(self.output.glob(f"nnfit/replica_*/{self.output.name}.exportgrid"))
                if native_inputs != set(exportgrids):
                    raise RuntimeError("native evolution would read a different replica selection")
            cmd = list(map(str, argv))
            info = {"status": "running", "started": now(), "command": cmd, "log": log.name}
            write_json(record, info)
            try:
                info["exit_status"] = self.launcher(cmd, cwd=self.root, env=self.env, log=log)
                if info["exit_status"]:
                    raise RuntimeError(f"{stage} exited with status {info['exit_status']} ({log})")
                resolved = []
                for path in outputs:
                    matches = sorted(path.parent.glob(path.name))
                    if len(matches) != 1 or not matches[0].is_file() or not matches[0].stat().st_size:
                        raise RuntimeError(f"{stage} expected exactly one nonempty native output: {path}")
                    resolved.append(matches[0])
            except BaseException as exc:
                write_json(record, dict(info, status="failed", ended=now(), error=str(exc)))
                raise
            write_json(record, dict(info, status="completed", ended=now(),
                                    outputs=[str(path.relative_to(self.root)) for path in resolved]))
        return record

    def prepare(self, *, download_eko=True):
        """Freeze native filtered commondata, FK hashes and the fitting covariance."""
        command = ["vp-setupfit", "--no-net", "--no-parallel"]
        if not download_eko:
            command.append("--no-eko-download")
        return self._run("prepare", [*command, "-o", self.output, self.card],
            [self.output / "md5", self.output / "tables/*fitting_covmat_table.csv"],
            verify_absent=[self.output])

    def replica_path(self, replica):
        if type(replica) is not int or replica < 1:
            raise ValueError("replica ID must be a positive integer")
        return self.output / "nnfit" / f"replica_{replica}"

    def train(self, replica):
        """Run one native replica, starting from the initialization in the runcard."""
        directory = self.replica_path(replica)
        name = self.output.name
        return self._run(f"train-{replica}", [
            "n3fit", "--no-net", "-o", self.output, self.card, replica,
        ], [directory / f"{name}.json", directory / f"{name}.exportgrid"],
            requires=["prepare"], verify_absent=[directory])

    def evolve(self, replicas, *, operator=None, polarized=None):
        """Apply the native theory's EKO operator and write the LHAPDF files."""
        replicas = tuple(replicas)
        if not replicas or len(set(replicas)) != len(replicas):
            raise ValueError("declare distinct replicas for evolution")
        name = self.output.name
        directories = [self.replica_path(replica) for replica in replicas]
        grids = [directory / f"{name}.dat" for directory in directories]
        exports = [directory / f"{name}.exportgrid" for directory in directories]
        command = ["evolven3fit", "--no-net", "evolve", self.output]
        if operator is not None:
            operator = Path(operator).resolve(strict=True)
            if polarized is not None:
                from eko.io import EKO

                with EKO.read(operator) as eko:
                    if eko.operator_card.configs.polarized != polarized:
                        raise ValueError("EKO polarization differs from the requested evolution")
            command.extend(["--load", operator])
        elif polarized is not None:
            raise ValueError("Polarization checks require an explicit EKO operator")
        return self._run("evolve", command,
                         [self.output / "nnfit" / f"{name}.info", *grids],
                         requires=[f"train-{replica}" for replica in replicas],
                         verify_absent=grids, exportgrids=exports)

    def postfit(self, minimum, *, chi2_nsigma, arclength_nsigma, integrability):
        """Retain all members passing the explicit native veto settings."""
        if type(minimum) is not int or minimum < 1:
            raise ValueError("minimum must be a positive integer")
        if any(not math.isfinite(value) or value <= 0 for value in
               (chi2_nsigma, arclength_nsigma, integrability)):
            raise ValueError("postfit veto thresholds must be finite and positive")
        name = self.output.name
        destination = self.output / "postfit"
        return self._run("postfit", [
            "postfit", "--at-least-nrep", "--chi2-threshold", chi2_nsigma,
            "--arclength-threshold", arclength_nsigma,
            "--integrability-threshold", integrability, minimum, self.output,
        ], [destination / "veto_count.json", destination / name / f"{name}.info",
            destination / name / f"{name}_0000.dat"], requires=["evolve"],
            verify_absent=[destination])

    def analyse(self, argv, artifacts, *, attempt=1):
        """Record a chosen native report or scientific validation command."""
        if type(attempt) is not int or attempt < 1:
            raise ValueError("analysis attempt must be a positive integer")
        outputs = [(self.root / Path(path)).resolve() for path in artifacts]
        if not outputs or not all(path.is_relative_to(self.root) for path in outputs):
            raise ValueError("analysis must declare outputs inside its run directory")
        stage = "analyse" if attempt == 1 else f"analyse-{attempt}"
        return self._run(stage, argv, outputs, requires=["evolve"], verify_absent=outputs)
