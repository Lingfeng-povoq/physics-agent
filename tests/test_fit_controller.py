"""Exercise scheduling, integrity and recovery without claiming native fit coverage."""

import fcntl
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from physics_agent.cli import main
from physics_agent.state.records import write_json
from physics_agent.tools import fit_checks
from physics_agent.validation.fit_study import validate
from physics_agent.workflows import fit
from physics_agent.workflows.fit_worker import launch
from physics_agent.workflows.recovery import read_json

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/fit-iteration-dis"


@pytest.fixture
def study(tmp_path, monkeypatch):
    spec = read_json(EXAMPLE / "pilot.json")
    spec["name"] = "toy"
    spec["runcard"] = str(EXAMPLE / spec["runcard"])
    spec["pool"] = {"initial": 2, "minimum": 2, "maximum": 3}
    spec["resources"]["workers"] = 2
    config = tmp_path / "fit.json"
    write_json(config, spec)
    logbook = {"started": [], "finished": [], "veto": {1}, "fail": [], "pin": "input"}

    def fake(argv, *, cwd, env, log, limits, lock_fd, cancel):
        log.write_text("synthetic\n")
        key = log.stem
        fitdir = cwd / "toy"

        def output(path, content="example"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)

        logbook["started"].append(key)
        if key in logbook["fail"]:
            logbook["fail"].remove(key)
            return 137
        if key == "inspect":
            write_json(cwd / "inspect.json", {"operator": str(config), "pin": logbook["pin"]})
        elif key == "prepare":
            output(fitdir / "md5")
            output(fitdir / "tables/fitting_covmat_table.csv")
        elif key == "audit":
            seeds = [{"replica": i, "mcseed": 10 + i} for i in read_json(cwd / "plans.json")["replicas"]]
            output(cwd / "pretrain/pretrain.json", json.dumps({"total_points": 9, "seeds": seeds}))
        elif key.startswith("train-"):
            if key == "train-1":
                time.sleep(0.045)
            replica = fitdir / "nnfit" / f"replica_{argv[-1]}"
            output(replica / "toy.json", "{}")
            output(replica / "toy.exportgrid")
        elif key == "screen":
            ids = [int(p.name.split("_")[1]) for p in sorted((fitdir / "nnfit").glob("replica_*"))]
            write_json(cwd / "screen.json", {"accepted": [i for i in ids if i not in logbook["veto"]]})
        elif key == "evolve":
            scratch = Path(env["TMPDIR"])
            assert scratch.parent == cwd
            (scratch / "expanded-operator").write_text("scratch")
            output(fitdir / "nnfit/toy.info")
            for replica in (fitdir / "nnfit").glob("replica_*"):
                output(replica / "toy.dat")
        elif key == "postfit":
            output(fitdir / "postfit/veto_count.json", "{}")
            output(fitdir / "postfit/toy/toy.info")
            output(fitdir / "postfit/toy/toy_0000.dat")
        elif key == "readback":
            output(cwd / "pdfsets/toy/toy_0000.dat")
            ids = read_json(argv[-1])["accepted"]
            write_json(
                cwd / "readback.json",
                {"error_members": len(ids), "set": "toy", "member_to_candidate": dict(enumerate(ids, 1))},
            )
        else:
            raise AssertionError(key)
        write_json(
            log.with_suffix(".worker.json"),
            {
                "cpu_seconds": 4.0,
                "peak_sampled_rss": 123,
                "argv": argv,
                "exit_code": 0,
                "monitor_errors": ["sample lost"],
            },
        )
        logbook["finished"].append(key)
        return 0

    monkeypatch.setattr(fit, "launch", fake)
    return config, tmp_path / "run", logbook


def test_static_and_existing_cli(study, capsys):
    cfg, root, log = study
    assert main(["fit", "plan", str(cfg)]) == 0
    assert json.loads(capsys.readouterr().out)["native_inputs"] == "unchecked"
    assert main(["fit", "run", str(cfg), "--output", str(root), "--pause-after", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "paused"
    assert main(["status", str(root)]) == 0
    assert json.loads(capsys.readouterr().out)["trained"] == [1]
    assert main(["fit", "resume", str(root)]) == 0
    assert json.loads(capsys.readouterr().out)["accepted"] == [2, 3]
    assert log["started"].count("train-1") == 1


@pytest.mark.parametrize(
    "key,value",
    [("sha256", "0" * 64), ("backend", "nnpdf-4.0.3"), ("extra", True), ("pool", {}), ("t0", "toy")],
)
def test_invalid_studies(study, key, value):
    cfg, root, log = study
    spec = read_json(cfg)
    spec[key] = value
    with pytest.raises(ValueError):
        validate(spec, spec["runcard"])
    assert not root.exists() and not log["started"]


def test_sealed_pool_and_no_duplicate_charges(study):
    cfg, root, log = study
    result = fit.run(root, config=cfg)
    assert result["status"] == "completed", result
    assert [r["accepted"] for r in result["rounds"]] == [1, 2]
    assert log["finished"].index("train-2") < log["finished"].index("train-1")
    assert log["started"].count("train-3") == 1
    assert log["started"].count("evolve") == 1
    assert not list(root.rglob("expanded-operator"))
    before = list(log["started"])
    assert fit.run(root) == result and log["started"] == before
    assert result["costs"]["measured_cpu_seconds"] == 4 * len(before)
    with pytest.raises(FileExistsError):
        fit.run(root, config=cfg)
    Path(result["set_directory"], "toy_0000.dat").write_text("tampered")
    with pytest.raises(ValueError, match="changed fit evidence"):
        fit.run(root)


def test_fifty_with_one_veto(study):
    cfg, root, log = study
    spec = read_json(cfg)
    spec["pool"].update(initial=50, minimum=50, maximum=53)
    write_json(cfg, spec)
    log["veto"] = {15}
    result = fit.run(root, config=cfg)
    assert result["status"] == "completed"
    assert [(r["pool"], r["accepted"]) for r in result["rounds"]] == [(50, 49), (51, 50)]
    assert "train-52" not in log["started"]
    assert 15 not in result["accepted"] and result["accepted"][1] == 10


def test_scientific_exhaustion_preserves_evidence(study):
    cfg, root, log = study
    log["veto"] = {1, 2}
    result = fit.run(root, config=cfg)
    assert result["status"] == "exhausted" and result["deficit"] == 1
    assert "evolve" not in log["started"] and fit.run(root) == result


@pytest.mark.parametrize(
    "stage", ["inspect", "prepare", "audit", "train-2", "screen", "evolve", "postfit", "readback"]
)
def test_only_retry_failed_work(study, stage):
    cfg, root, log = study
    log["fail"] = [stage]
    result = fit.run(root, config=cfg)
    assert result["status"] == "failed" and "OOM" not in result["error"]
    if stage in ("inspect", "prepare", "audit"):
        assert not any(k.startswith("train") for k in log["started"])
    assert fit.run(root)["status"] == "completed"
    assert log["started"].count("train-1") == 1
    assert log["started"].count("train-2") == (2 if stage == "train-2" else 1)
    if stage == "train-2":
        one, two = sorted((root / "attempts/train-2").glob("*/seeds.json"))
        assert one.read_bytes() == two.read_bytes()
    if stage == "readback":
        assert log["started"].count("postfit") == 1


@pytest.mark.parametrize("outer", ["running", "failed"])
def test_lost_confirmation(study, outer):
    cfg, root, log = study
    fit.run(root, config=cfg, pause_after=1)
    receipt = root / "attempts/train-1/0001/receipt.json"
    write_json(receipt, dict(read_json(receipt), status=outer))
    assert fit.run(root)["status"] == "completed"
    assert read_json(receipt)["reconciled"] and log["started"].count("train-1") == 1


def test_conflicting_exit_never_counted_as_success(study):
    cfg, root, log = study
    fit.run(root, config=cfg, pause_after=1)
    receipt = root / "attempts/train-1/0001/receipt.json"
    write_json(receipt, dict(read_json(receipt), status="running"))
    worker = receipt.parent / "train-1.worker.json"
    write_json(worker, dict(read_json(worker), exit_code=None))
    assert "conflicting" in fit.run(root)["error"]
    assert log["started"].count("train-1") == 1


def test_exclusive_writer_pins_and_cap(study):
    cfg, root, log = study
    log["fail"] = ["train-1"] * 3
    fit.run(root, config=cfg)
    with (root / ".controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(ValueError, match="owns"):
            fit.run(root)
    log["pin"] = "changed"
    assert "runtime changed" in fit.run(root)["error"]
    log["pin"] = "input"
    assert fit.run(root)["status"] == "failed"
    assert "attempts exhausted" in fit.run(root)["error"]
    assert log["started"].count("train-1") == 2
    (root / "runcard.yml").write_text("changed")
    with pytest.raises(ValueError, match="digest"):
        fit.run(root)


def test_member_map_checks_both_links(study):
    cfg, root, _ = study
    root = root / "toy"
    pool = {"accepted": [1, 10], "order": [1, 10, 2], "masks": {"Total": [True, True, False]}}
    post = root / "postfit"
    (post / "toy").mkdir(parents=True)
    write_json(
        post / "veto_count.json",
        dict(pool["masks"], chi2_threshold=4.0, arclength_threshold=4.0, integrability_threshold=0.5),
    )
    for i, r in enumerate(pool["accepted"], 1):
        source = root / "nnfit" / f"replica_{r}"
        source.mkdir(parents=True)
        (source / "toy.dat").write_text(str(i))
        (post / f"replica_{i}").symlink_to(source)
        (post / "toy" / f"toy_{i:04d}.dat").symlink_to(source / "toy.dat")
    assert fit_checks.verify_roster(read_json(cfg), root, pool) == [1, 10]
    bad = post / "toy/toy_0002.dat"
    bad.unlink()
    bad.symlink_to(root / "nnfit/replica_1/toy.dat")
    with pytest.raises(ValueError, match="member 2"):
        fit_checks.verify_roster(read_json(cfg), root, pool)


def test_real_worker_lifecycle(tmp_path):
    pytest.importorskip("psutil")
    limits = {"worker_rss_mib": 100, "stage_seconds": 3}
    with (tmp_path / "lock").open("a") as lock:

        def call(name, code):
            return launch(
                [sys.executable, "-c", code],
                cwd=tmp_path,
                env=os.environ.copy(),
                log=tmp_path / f"{name}.log",
                limits=limits,
                lock_fd=lock.fileno(),
                cancel=threading.Event(),
            )

        assert call("exit", "raise SystemExit(137)") == 137
        info = read_json(tmp_path / "exit.worker.json")
        assert info["stop_reason"] is None and info["cpu_seconds"] is not None
        limits["stage_seconds"] = 0.1
        with pytest.raises(RuntimeError, match="timeout"):
            call("timeout", "import time; time.sleep(5)")
        assert read_json(tmp_path / "timeout.worker.json")["stop_reason"] == "timeout"


def test_missing_t0_error_member_and_contract(study):
    cfg, _root, _ = study
    spec = read_json(cfg)
    with pytest.raises(ValueError, match="conflicts"):
        fit_checks.check_card(spec, {"theory": {"theoryid": 200}})
    from types import SimpleNamespace

    pdf = SimpleNamespace(get_members=lambda: 2, infopath=cfg)

    def load(name, i):
        if i == 1:
            raise FileNotFoundError(f"{name}_0001.dat")
        return SimpleNamespace(memberID=0, xfxQ=lambda *args: 1.0)

    with pytest.raises(FileNotFoundError, match="_0001"):
        fit_checks.cold_pdf(pdf, "test", SimpleNamespace(mkPDF=load, setVerbosity=lambda i: None))


def test_wrong_native_option(monkeypatch):
    import subprocess

    monkeypatch.setattr(fit_checks.shutil, "which", lambda name: sys.executable)
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], 0, "--no-net")
    )
    with pytest.raises(ValueError, match="incompatible vp-setupfit"):
        fit_checks.check_tools()
