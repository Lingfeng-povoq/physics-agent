"""One local coordinator for real-data fits. Native attempts never share writable output."""

import fcntl
import os
import shutil
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

from physics_agent.state.records import event, files_record, now, sha256, write_json
from physics_agent.tools.pdf_fitting import NativeFit
from physics_agent.validation.fit_study import plan, validate
from physics_agent.workflows.fit_worker import launch
from physics_agent.workflows.recovery import canonical_hash, read_json


def _evidence(directory):
    paths = [p for p in directory.rglob("*") if p != directory / "receipt.json"]
    return {
        "files": files_record(paths, directory),
        "links": {str(p.relative_to(directory)): os.readlink(p) for p in paths if p.is_symlink()},
    }


def _verify(directory, identity):
    receipt = read_json(directory / "receipt.json")
    if (
        receipt["status"] != "completed"
        or receipt["identity"] != identity
        or receipt["evidence"] != _evidence(directory)
    ):
        raise ValueError(f"changed fit evidence or inputs: {directory}")
    return directory


def _environment():
    env = os.environ.copy()
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "TF_NUM_INTRAOP_THREADS",
        "TF_NUM_INTEROP_THREADS",
    ):
        env[key] = "1"
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    return env


def _cost(root):
    records = [read_json(p) for p in (root / "attempts").rglob("*.worker.json")]
    return {
        "invocations": len(records),
        "measured_cpu_seconds": sum(row["cpu_seconds"] or 0 for row in records),
        "unknown_cpu": sum(row["cpu_seconds"] is None for row in records),
        "peak_sampled_worker_rss": max((r["peak_sampled_rss"] for r in records), default=0),
    }


class Controller:
    def __init__(self, root, lock, state):
        self.root, self.state = root, state
        self.study = read_json(root / "study.json")
        self.name = self.study["name"]
        self.card = root / "runcard.yml"
        validate(self.study, self.card)
        self.identity = canonical_hash(self.study)
        if self.identity != state["study_hash"]:
            raise ValueError("frozen study changed")
        self.cancel = threading.Event()
        self.launcher = partial(
            launch, limits=self.study["resources"], lock_fd=lock.fileno(), cancel=self.cancel
        )
        self.env = _environment()
        self.env.pop("PYTHONOPTIMIZE", None)

    def save(self, **changes):
        self.state.update(changes, updated=now(), costs=_cost(self.root))
        write_json(self.root / "workflow.json", self.state)
        event(self.root, self.state["stage"], status=self.state["status"])

    def run_check(self, path, label, *args):
        command = [
            sys.executable,
            "-m",
            "physics_agent.tools.fit_checks",
            label,
            f"{label}.json",
            *map(str, args),
        ]
        if self.launcher(command, cwd=path, env=self.env, log=path / f"{label}.log"):
            raise RuntimeError(f"{label} failed, see {path / (label + '.log')}")
        return read_json(path / f"{label}.json")

    def step(self, key, operation, *, fresh=False, training=False):
        parent = self.root / "attempts" / key
        parent.mkdir(parents=True, exist_ok=True)
        prior = sorted(p for p in parent.iterdir() if p.is_dir())
        if not fresh:
            done = [
                p
                for p in prior
                if (p / "receipt.json").is_file()
                and read_json(p / "receipt.json")["status"] == "completed"
            ]
            if done:
                if len(done) != 1:
                    raise ValueError(f"duplicate completion: {key}")
                return _verify(done[0], self.identity)
        number = len(prior) + 1
        if training and number > 1 + self.study["resources"]["training_retries"]:
            raise RuntimeError(f"training attempts exhausted: {key}")
        if self.cancel.is_set():
            raise InterruptedError("controller interrupted")
        path = parent / f"{number:04d}"
        path.mkdir()
        write_json(path / "study.json", self.study)
        record = {"stage": key, "attempt": number, "started": now(), "identity": self.identity}
        receipt = path / "receipt.json"
        write_json(receipt, dict(record, status="running"))
        try:
            operation(path)
            evidence = _evidence(path)
        except BaseException as exc:
            write_json(receipt, dict(record, status="failed", ended=now(), error=str(exc)))
            raise
        write_json(receipt, dict(record, status="completed", ended=now(), evidence=evidence))
        return path

    def native(self, path):
        return NativeFit(path, env=self.env, launcher=self.launcher)

    def clone(self, source, path):
        shutil.copytree(source / self.name, path / self.name)
        for p in ("runcard.yml", "fit.json", "prepare.json", "prepare.log"):
            shutil.copy2(source / p, path / p)
        for pattern in ("train-*.json", "train-*.log", "evolve.json", "evolve.log"):
            for p in source.glob(pattern):
                if not p.name.endswith(".worker.json"):
                    shutil.copy2(p, path / p.name)
        return self.native(path)

    def prepare_inputs(self, path):
        fit = NativeFit.create(
            path / "native", self.card, self.name, env=self.env, launcher=self.launcher
        )
        fit.prepare(download_eko=False)

    def audit(self, path):
        pool = self.study["pool"]
        write_json(
            path / "plans.json",
            {
                "replicas": list(range(1, pool["maximum"] + 1)),
                "postfit": dict(self.study["veto"], minimum=pool["minimum"]),
            },
        )
        args = [
            sys.executable,
            "-m",
            "physics_agent.tools.fit_preflight",
            str(self.prepared / self.name),
            "plans.json",
            "pretrain",
        ]
        if self.launcher(args, cwd=path, env=self.env, log=path / "audit.log"):
            raise RuntimeError(f"data audit failed, see {path / 'audit.log'}")
        read_json(path / "pretrain/pretrain.json")

    def recover_training(self, i):
        """Finish a lost coordinator acknowledgement, never infer failure from a stale PID."""
        key = f"train-{i}"
        stages = sorted((self.root / "attempts" / key).glob("*/receipt.json"))
        if not stages:
            return
        receipt = stages[-1]
        record = read_json(receipt)
        if record["status"] not in ("running", "failed"):
            return
        path = receipt.parent
        if not (path / "fit.json").is_file():
            return
        native = path / f"{key}.json"
        worker = path / f"{key}.worker.json"
        result = read_json(native) if native.exists() else {}
        usage = read_json(worker) if worker.exists() else {}
        replica = self.native(path).replica_path(i)
        outputs = [replica / f"{self.name}.{suffix}" for suffix in ("json", "exportgrid")]
        if (
            result.get("status") == "completed"
            and result.get("exit_status") == 0
            and usage.get("exit_code") == 0
            and not usage.get("stop_reason")
            and usage["argv"] == result["command"]
            and result["command"][-1] == str(i)
            and record["identity"] == self.identity
            and sha256(path / "runcard.yml") == self.study["sha256"]
            and read_json(path / "seeds.json") == self.seeds[i - 1]
            and all(p.is_file() and p.stat().st_size for p in outputs)
        ):
            read_json(outputs[0])
            write_json(
                receipt,
                dict(record, status="completed", ended=now(), reconciled=True, evidence=_evidence(path)),
            )
        elif all(p.exists() for p in outputs) or usage.get("exit_code") == 0:
            raise ValueError(f"conflicting training evidence for {key}; review before retry")
        elif record["status"] == "running":
            write_json(receipt, dict(record, status="interrupted", ended=now()))

    def train(self, i):
        self.recover_training(i)

        def run(path):
            write_json(path / "seeds.json", self.seeds[i - 1])
            fit = self.clone(self.prepared, path)
            limits = dict(self.study["resources"])
            limits["worker_rss_mib"] //= limits["workers"]
            fit = replace(fit, launcher=partial(self.launcher, limits=limits))
            fit.train(i)
            read_json(fit.replica_path(i) / f"{self.name}.json")

        return self.step(f"train-{i}", run, training=True)

    def screen(self, path):
        fit = self.clone(self.prepared, path)
        for i, source in sorted(self.trained.items()):
            shutil.copytree(self.native(source).replica_path(i), fit.replica_path(i))
            for suffix in ("log", "json"):
                filename = f"train-{i}.{suffix}"
                shutil.copy2(source / filename, path / filename)
        self.run_check(path, "screen", fit.output, self.pretrain)

    def evolve(self, path, source, operator):
        # EKO.read unpacks a full operator and may leave its temporary directory behind.
        if shutil.disk_usage(path).free < Path(operator).stat().st_size:
            raise OSError("insufficient space to unpack EKO in the fit directory")
        with tempfile.TemporaryDirectory(prefix="eko-work-", dir=path) as temporary:
            native = self.clone(source, path)
            local = replace(native, env=dict(native.env, TMPDIR=temporary))
            local.evolve(sorted(self.trained), operator=operator)

    def train_pool(self, target, pause_after):
        workers = self.study["resources"]["workers"]
        with ThreadPoolExecutor(max_workers=workers) as executor:
            while len(self.trained) < target:
                if (self.root / "PAUSE").exists() or (pause_after and len(self.trained) >= pause_after):
                    self.save(status="paused", active=[])
                    return False
                count = len(self.trained)
                end = min(target, count + workers, pause_after or target)
                batch = list(range(count + 1, end + 1))
                self.save(stage="train", active=batch)
                futures = {i: executor.submit(self.train, i) for i in batch}
                try:
                    for i, future in futures.items():
                        self.trained[i] = future.result()
                except KeyboardInterrupt:
                    self.cancel.set()
                    raise
                self.save(trained=sorted(self.trained), active=[])
        if (self.root / "PAUSE").exists() or (pause_after and len(self.trained) >= pause_after):
            self.save(status="paused", active=[])
            return False
        return True

    def execute(self, pause_after):
        self.save(status="running", stage="inspect", error=None, active=[])
        check = self.step("inspect", lambda p: self.run_check(p, "inspect", self.card), fresh=True)
        inspection = read_json(check / "inspect.json")
        fingerprint = canonical_hash(inspection)
        if self.state.get("runtime_hash", fingerprint) != fingerprint:
            raise ValueError("native inputs or runtime changed")
        self.save(stage="prepare", runtime_hash=fingerprint)
        self.prepared = self.step("prepare", self.prepare_inputs) / "native"
        self.save(stage="audit")
        self.pretrain = self.step("audit", self.audit) / "pretrain"
        details = read_json(self.pretrain / "pretrain.json")
        self.seeds = details["seeds"]
        self.save(points=details["total_points"], pretrain=str(self.pretrain))
        pool = self.study["pool"]
        self.trained = {}
        target = pool["initial"]
        rounds = []
        while self.train_pool(target, pause_after):
            self.save(stage="screen")
            source = self.step(f"screen-{target}", self.screen)
            report = read_json(source / "screen.json")
            passed = len(report["accepted"])
            rounds.append({"pool": target, "accepted": passed, "evidence": str(source / "screen.json")})
            self.save(rounds=rounds, accepted=report["accepted"])
            deficit = pool["minimum"] - passed
            if deficit <= 0:
                break
            if target == pool["maximum"]:
                self.save(status="exhausted", deficit=deficit)
                return
            target = min(pool["maximum"], target + deficit)
        else:
            return
        self.save(stage="evolve")
        evolved = self.step("evolve", lambda p: self.evolve(p, source, inspection["operator"]))
        self.save(stage="postfit")
        post = self.step(
            "postfit", lambda p: self.clone(evolved, p).postfit(pool["minimum"], **self.study["veto"])
        )
        self.save(stage="readback", native_fit=str(post / self.name))
        release = self.step(
            "readback", lambda p: self.run_check(p, "readback", post / self.name, source / "screen.json")
        )
        result = read_json(release / "readback.json")
        self.save(
            stage="readback",
            status="completed",
            set_directory=str(release / "pdfsets" / self.name),
            readback=str(release / "readback.json"),
            error_members=result["error_members"],
            scientific_scope="native veto and grid checks only",
            independent_review="not_assessed",
        )


def _check_terminal(root, identity, state):
    keys = [
        "prepare",
        "audit",
        *[f"train-{i}" for i in state["trained"]],
        *[f"screen-{r['pool']}" for r in state["rounds"]],
    ]
    if state["status"] == "completed":
        keys.extend(("evolve", "postfit", "readback"))
    for key in keys:
        (directory,) = [
            p.parent
            for p in (root / "attempts" / key).glob("*/receipt.json")
            if read_json(p)["status"] == "completed"
        ]
        _verify(directory, identity)
    if state["status"] == "completed":
        # The final verified stage in a completed study is always readback.
        readback = directory / "readback.json"
        result = read_json(readback)
        if (
            Path(state["readback"]) != readback
            or Path(state["set_directory"]) != directory / "pdfsets" / result["set"]
            or not Path(state["set_directory"]).is_dir()
            or result["error_members"] != state["error_members"]
            or list(result["member_to_candidate"].values()) != state["accepted"]
        ):
            raise ValueError("inconsistent delivered fit")


def run(root, *, config=None, pause_after=None):
    root = Path(root).resolve()
    if pause_after is not None and pause_after < 1:
        raise ValueError("pause-after must be positive")
    if config is not None:
        spec = plan(config)
        root.mkdir(parents=True, exist_ok=False)
    elif not (root / "workflow.json").is_file():
        raise ValueError("missing fit workflow")
    with (root / ".controller.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("a controller or native worker still owns this run") from exc
        if config is not None:
            write_json(root / "study.json", spec["study"])
            shutil.copy2(spec["source"], root / "runcard.yml")
            state = {
                "schema": "fit-run/v1",
                "study_hash": canonical_hash(spec["study"]),
                "started": now(),
                "directory": str(root),
                "trained": [],
                "rounds": [],
            }
        else:
            state = read_json(root / "workflow.json")
            if state.get("schema") != "fit-run/v1" or state["directory"] != str(root):
                raise ValueError("wrong workflow type or directory")
        controller = Controller(root, lock, state)
        if state.get("status") in {"completed", "exhausted"}:
            _check_terminal(root, controller.identity, state)
            return state
        (root / "PAUSE").unlink(missing_ok=True)
        try:
            controller.execute(pause_after)
        except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - record every failure at the workflow boundary
            controller.save(
                status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                active=[],
                error=f"{type(exc).__name__}: {exc}",
            )
        return state


def command(args):
    if args.action == "plan":
        return plan(args.config), 0
    result = run(args.output, config=getattr(args, "config", None), pause_after=args.pause_after)
    return result, {"completed": 0, "paused": 0, "interrupted": 130, "exhausted": 3}.get(
        result["status"], 1
    )
