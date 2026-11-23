"""Explicit, bounded retrieval of the public assets listed in a task."""

from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
import urllib.request

from physics_agent.state.records import files_record, sha256, write_json


def prepare_assets(task, root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    receipts = []
    for asset in task["assets"]:
        archive = root / asset["name"]
        if archive.exists() and sha256(archive) != asset["sha256"]:
            raise ValueError(f"Existing archive checksum mismatch: {archive}; preserve it and resolve the version explicitly")
        if not archive.exists():
            partial = archive.with_suffix(archive.suffix + ".partial")
            try:
                with urllib.request.urlopen(asset["url"], timeout=45) as response, partial.open("wb") as stream:
                    length = response.headers.get("Content-Length")
                    if length and int(length) > asset["max_bytes"]:
                        raise ValueError(f"Download budget exceeded: {asset['name']}")
                    size = 0
                    while block := response.read(1024 * 1024):
                        size += len(block)
                        if size > asset["max_bytes"]:
                            raise ValueError(f"Download budget exceeded: {asset['name']}")
                        stream.write(block)
                if sha256(partial) != asset["sha256"]:
                    raise ValueError(f"Downloaded archive checksum mismatch: {asset['name']}")
                partial.replace(archive)
            finally:
                partial.unlink(missing_ok=True)
        if archive.stat().st_size > asset["max_bytes"]:
            raise ValueError("Cached archive exceeds the configured budget")
        destination = root / asset["destination"]
        destination.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="pdf-agent-extract-", dir=root) as staging:
            selected, directories, expanded = [], [], 0
            with tarfile.open(archive) as bundle:
                for member in bundle:
                    path = PurePosixPath(member.name)
                    if path.is_absolute() or ".." in path.parts:
                        raise ValueError("Unsafe archive path")
                    if not path.parts or path.parts[0] != asset["archive_root"]:
                        raise ValueError(f"Unexpected archive root in {member.name}")
                    if member.isdir():
                        # NNPDF detects legacy theories by the presence of the
                        # compound/ directory, even when the selected dataset
                        # has no compound file. Preserve archive structure.
                        directory = Path(staging) / member.name
                        directory.mkdir(parents=True, exist_ok=True)
                        directories.append(str(path))
                        continue
                    if not member.isfile():
                        raise ValueError("Archive links and special files are unsupported")
                    if asset["select"] and asset["select"] not in member.name:
                        continue
                    expanded += member.size
                    if expanded > asset["max_expanded_bytes"]:
                        raise ValueError("Extraction budget exceeded")
                    # Python 3.11 supports the data extraction filter from 3.11.4.
                    bundle.extract(member, staging, filter="data")
                    selected.append(Path(staging) / member.name)
            if not selected:
                raise ValueError("The archive selector matched no files")
            records = files_record(selected, Path(staging))
            for path in selected:
                target = destination / path.relative_to(staging)
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and sha256(target) != sha256(path):
                    raise ValueError(f"Conflicting existing asset: {target}; choose a fresh assets directory")
            for directory in directories:
                (destination / directory).mkdir(parents=True, exist_ok=True)
            for path in selected:
                target = destination / path.relative_to(staging)
                if not target.exists():
                    shutil.copyfile(path, target)
            receipt = {"asset": asset, "files": records, "directories": directories}
            write_json(root / (asset["name"] + ".receipt.json"), receipt)
            receipts.append(receipt)
    return receipts


def verify_assets(task, root):
    """Require the prepared pinned inputs; do not silently use an unrelated cache."""
    import json

    root = Path(root)
    result = []
    for asset in task["assets"]:
        receipt_path = root / (asset["name"] + ".receipt.json")
        if not receipt_path.exists():
            raise FileNotFoundError(f"Unprepared asset {asset['name']}; run physics-agent prepare TASK --assets-dir PATH")
        receipt = json.loads(receipt_path.read_text())
        if receipt["asset"] != asset:
            raise ValueError(f"Asset definition changed: {asset['name']}")
        for directory in receipt.get("directories", []):
            if not (root / asset["destination"] / directory).is_dir():
                raise ValueError(f"Prepared asset structure changed: {directory}")
        for record in receipt["files"]:
            path = root / asset["destination"] / record["path"]
            if not path.is_file() or sha256(path) != record["sha256"]:
                raise ValueError(f"Prepared input missing or modified: {path}")
        result.append(receipt)
    return result
