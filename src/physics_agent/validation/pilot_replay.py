"""Run a declared calculation in a fresh, offline replay worker."""

from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
import uuid

from physics_agent.state.records import now, write_json
from .submission_score import _digest, _file, _json


def _mount(src, dest, *, readonly=True):
    source = str(Path(src).resolve(strict=True))
    if "," in source:
        raise ValueError("Docker replay bind paths cannot contain commas")
    return f"type=bind,src={source},dst={dest}" + (",readonly" if readonly else "")



def verify_public(public):
    """Verify the exact input bytes before mounting the public snapshot."""
    root = Path(public).resolve(strict=True)
    manifest = _file(root, "INPUT-SHA256")
    seen = set()
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name in seen or _digest(_file(root, name)) != digest:
            raise ValueError(f"duplicate or unverified public file: {name}")
        seen.add(name)
    actual = {p.relative_to(root).as_posix() for p in (root / "inputs").rglob("*") if p.is_file()}
    if not actual or actual != seen:
        raise ValueError("public manifest does not exactly cover the input tree")
    specifications = _file(root, "PUBLIC-SHA256")
    required = {"INPUT-SHA256", "PROMPT.md", "OUTPUT.md", "PRECISION.json"}
    found = set()
    for line in specifications.read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name not in required or name in found or _digest(_file(root, name)) != digest:
            raise ValueError(f"invalid public specification entry: {name}")
        found.add(name)
    if found != required:
        raise ValueError("public specification files are not completely bound")
    return _digest(specifications)


def stage_sources(snapshot, dest, declared):
    """Mount only the declared calculation sources, never the previous answers."""
    submission, digest = _json(_file(snapshot, "submission.json"))
    paths = submission["runner_files"]
    if (not isinstance(paths, list) or "reproduce.sh" not in paths
            or len(paths) != len(set(paths))):
        raise ValueError("declare distinct calculation source paths including reproduce.sh")
    reserved = {"submission.json", "values.json", "trace.json", "EVIDENCE.md"}
    for name in paths:
        if Path(name).name in reserved:
            raise ValueError("a saved result cannot be a replay source")
        source = _file(snapshot, name)
        if _digest(source) != declared.get(name):
            raise ValueError(f"calculation source digest mismatch: {name}")
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return submission, digest


def worker_run(public, code, output, science_env, image_id, log, *, timeout=180, b_tree=None):
    """Use a pinned image and an isolated user, resource scope and writable output."""
    # The native console scripts use the installed absolute shebang path.
    science = str(Path(science_env).resolve(strict=True))
    output = Path(output).resolve()
    if not output.is_dir() or any(output.iterdir()):
        raise ValueError("worker output must be a fresh empty directory")
    if not image_id.startswith("sha256:") or len(image_id) != 71:
        raise ValueError("specify the audited Docker image ID")
    name = "pdf-pilot-" + uuid.uuid4().hex
    bindings = [_mount(public, "/public"), _mount(code, "/candidate"),
                _mount(output, "/out", readonly=False), _mount(science, science)]
    if b_tree is not None:
        bindings.append(_mount(b_tree, "/pdf-agent"))
    args = [
        "docker", "run", "--rm", "--pull", "never", "--name", name, "--network", "none",
        "--read-only", "--user", f"{output.stat().st_uid}:{output.stat().st_gid}",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--cpus", "1", "--pids-limit", "64", "--memory", "2g", "--memory-swap", "2g",
        "--tmpfs", "/tmp:rw,nosuid,nodev,size=134217728", "-w", "/candidate",
    ]
    for bind in bindings:
        args.extend(("--mount", bind))
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
        args.extend(("-e", f"{key}=1"))
    args.extend(("-e", f"SCIENCE_PREFIX={science}", "-e", "HOME=/tmp",
                 "-e", "MPLCONFIGDIR=/tmp/mpl", "-e", "PYTHONNOUSERSITE=1",
                 "-e", "PYTHONDONTWRITEBYTECODE=1"))
    if b_tree is not None:
        args.extend(("-e", "PYTHONPATH=/pdf-agent/src"))
    args.extend((image_id, "/bin/bash", "-c",
                 'ulimit -v 4194304; export PATH="$SCIENCE_PREFIX/bin:$PATH"; '
                 'exec /bin/bash /candidate/reproduce.sh /public /out'))
    z = monotonic()
    record = {"started": now(), "network": "none", "image_id": image_id,
              "command": args, "exit_status": None, "timed_out": False,
              "as_limit_bytes": 4294967296, "memory_limit_bytes": 2147483648}
    with Path(log).open("xb") as stream:
        try:
            record["exit_status"] = subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT,
                                                   timeout=timeout, check=False).returncode
        except subprocess.TimeoutExpired:
            record["timed_out"] = True
            subprocess.run(["docker", "rm", "-f", name], stdout=stream, stderr=subprocess.STDOUT,
                           timeout=15, check=False)
    return {**record, "ended": now(), "elapsed_seconds": monotonic()-z, "log_sha256": _digest(Path(log))}


def attest_replay(snapshot, public, destination, science_env, image_id, *, b_tree=None):
    """Re-execute a snapshot and bind fresh numerical output to its submitted artifacts."""
    snapshot = Path(snapshot).resolve(strict=True)
    public = Path(public).resolve(strict=True)
    destination = Path(destination).resolve()
    destination.mkdir()
    out = destination / "output"
    out.mkdir()
    submission, digest = _json(_file(snapshot, "submission.json"))
    artifacts = submission["artifact_sha256"]
    evidence = {"submission_sha256": digest,
                "public_manifest_sha256": verify_public(public),
                "status": "failed"}
    try:
        original = {}
        for name in ("values.json", "trace.json"):
            src = _file(snapshot, name)
            obj, h = _json(src)
            if artifacts.get(name) != h:
                raise ValueError(f"unbound submitted artifact: {name}")
            original[name] = obj
        if original["values.json"] != submission["values"]:
            raise ValueError("submission and values.json disagree")
        with TemporaryDirectory(prefix="pdf-replay-sources-") as work:
            stage_sources(snapshot, Path(work), artifacts)
            evidence["worker"] = worker_run(public, work, out, science_env, image_id,
                                            destination/"worker.log", b_tree=b_tree)
        if evidence["worker"]["exit_status"] != 0:
            raise RuntimeError("calculation did not complete during replay")
        hashes = {}
        for name, obj in original.items():
            reproduced, checksum = _json(_file(out, name))
            if json.dumps(reproduced, sort_keys=True, allow_nan=False) != json.dumps(
                    obj, sort_keys=True, allow_nan=False):
                raise ValueError(f"replayed {name} differs from the submission")
            hashes[name] = checksum
        evidence.update(status="passed", output_sha256=hashes)
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        evidence["detail"] = str(error)
    write_json(destination/"replay.json", evidence)
    return evidence


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("public", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("science_env", type=Path)
    parser.add_argument("image_id")
    parser.add_argument("--b-tree", type=Path)
    args = parser.parse_args()
    result = attest_replay(args.snapshot, args.public, args.destination, args.science_env,
                           args.image_id, b_tree=args.b_tree)
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
