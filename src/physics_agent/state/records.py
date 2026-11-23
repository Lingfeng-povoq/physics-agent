"""Small, inspectable execution records. No service or database is required."""

from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def files_record(paths, relative_to):
    root = Path(relative_to)
    return [
        {"path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": sha256(p)}
        for p in sorted(map(Path, paths)) if p.is_file()
    ]


def environment():
    from physics_agent import __version__

    package = Path(__file__).resolve().parents[1]
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "physics_agent": __version__,
        "packages": dict(sorted((d.metadata["Name"], d.version) for d in metadata.distributions())),
        "agent_sources": files_record(package.rglob("*.py"), package),
    }


def event(run_dir, stage, **details):
    with (Path(run_dir) / "events.jsonl").open("a") as stream:
        stream.write(json.dumps({"time": now(), "stage": stage, **details}, ensure_ascii=False) + "\n")
