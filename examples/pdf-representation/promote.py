"""Expose a distinct, project-compatible LHAPDF identity for a native conversion."""

import argparse
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from ruamel.yaml import YAML

from physics_agent.tools.pdf_statistics import ONE_SIGMA_CL


def promote(source, dest):
    """Retain all grid bytes; repair only metadata in a new named set."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", dest.name):
        raise ValueError("Use a standalone LHAPDF set name")
    if dest.exists() or dest.is_symlink() or source.name == dest.name:
        raise ValueError("Use a new grid with a name distinct from the raw native grid")
    dest.parent.mkdir(parents=True, exist_ok=True)
    info = source / f"{source.name}.info"
    yaml = YAML(typ="safe")
    meta = yaml.load(info)
    num = meta["NumMembers"]
    error_type = meta["ErrorType"]
    if error_type not in {"replicas", "symmhessian", "hessian"}:
        raise ValueError("Only ordinary PDF error sets are supported")
    grid_files = [source / f"{source.name}_{i:04d}.dat" for i in range(num)]
    if set(grid_files) != set(source.glob("*.dat")):
        raise ValueError("Output member file axis disagrees with NumMembers")
    lines = [line for line in info.read_text().splitlines() if not line.startswith("SetIndex:")]
    if error_type == "symmhessian" and "ErrorConfLevel" not in meta:
        lines.append(f"ErrorConfLevel: {ONE_SIGMA_CL:.15g}")
    expected = ["central"] + [("replica" if error_type == "replicas" else "error")] * (num - 1)
    changes = []
    with TemporaryDirectory(prefix=f".{dest.name}.", dir=dest.parent) as temp:
        staged = Path(temp) / dest.name
        staged.mkdir()
        (staged/f"{dest.name}.info").write_text("\n".join(lines) + "\n")
        for i, (path, member_type) in enumerate(zip(grid_files, expected, strict=True)):
            head, sep, body = path.read_bytes().partition(b"---")
            if not sep:
                raise ValueError(f"Missing LHAPDF grid body: {path}")
            types = [l for l in head.splitlines() if l.startswith(b"PdfType:")]
            if len(types) != 1:
                raise ValueError(f"Expected one PdfType field: {path}")
            old = types[0]
            legacy_header = {"replicas": b"PdfType: replica", "hessian": b"PdfType: centra"}
            if i == 0 and old == legacy_header.get(error_type):
                remove_draw = error_type == "replicas"
                head = b"\n".join(
                    b"PdfType: central" if line == old else line
                    for line in head.splitlines()
                    if not (remove_draw and line.startswith(b"FromHessReplica:"))
                ) + b"\n"
                changes.append({"member": i, "raw": old.decode(), "published": "PdfType: central",
                                "removed": "FromHessReplica" if remove_draw else None})
            elif old != f"PdfType: {member_type}".encode():
                raise ValueError(f"Unexpected native member header: {path}")
            (staged / f"{dest.name}_{i:04d}.dat").write_bytes(head+sep+body)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        staged.rename(dest)
    return {"raw": str(source.resolve()), "grid": str(dest.resolve()), "NumMembers": num,
            "ErrorType": error_type, "removed_SetIndex": meta.get("SetIndex"),
            "member_header_changes": changes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(promote(args.source, args.destination), indent=2))


if __name__ == "__main__":
    main()
