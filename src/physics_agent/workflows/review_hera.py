"""Project the frozen M3 HERA318 study into an evolution review."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from physics_agent.state.records import sha256
from physics_agent.workflows.handoff import issue, require

ARCHIVE_SHA = "4333d276de60776d5f166adfe58351051b16d011acb3a40ab1ee249a11b4fce1"


def prepare(study, name, archive, *, minimum="self", allow_general=False):
    import numpy as np

    require(sha256(archive) == ARCHIVE_SHA, "expected PDF_Agent_M3_HERA318_v1.zip")
    task = {
        "id": name,
        "parent_id": "hera318-readback",
        "coordinator": "coordinator",
        "role": "evolution",
        "minimum": minimum,
        "max_attempts": 2,
        "allow_general": allow_general,
        "required": ["audit_members", "check_readback"],
        "question": "Where do evolved predictions differ from the network beyond 3e-6 + 3e-6*abs(network)?",
        "deliverable": "For each round and candidate give the published error member (0 if absent), signed failed point differences, maximum absolute difference and change in real chi2 per point using cov_fit. Use evolved minus network.",
        "stop": "One pass. Stop on axis or covariance conflicts. Preserve the original postfit and tolerance.",
    }
    keys = (
        "dataset",
        "point_id",
        "planned_replicas",
        "postfit_origins",
        "network",
        "evolved",
        "real",
        "cov_fit",
    )
    with ZipFile(archive) as source, TemporaryDirectory() as tmp:
        paths, reference = [], {}
        for run in ("round1", "round2"):
            rows = reference[run] = {}
            analysis = json.loads(source.read(f"{run}/analysis.json"))
            for candidate, member in analysis["members"].items():
                check = member["off_node_readback"]
                errors = check["failures"]
                rows[candidate] = {
                    "n": analysis["points"],
                    "published_error_member_or_zero": member["postfit_member"] or 0,
                    "max_abs": check["max_abs"],
                    "delta_chi2_per_point": check["change_in_real_chi2_per_point_using_grid"],
                    "failures": {
                        "count": len(errors),
                        **{f"{r['dataset']}/{r['id']}": r["evolved_minus_network"] for r in errors},
                    },
                }
            with np.load(io.BytesIO(source.read(f"{run}/predictions.npz")), allow_pickle=False) as data:
                path = Path(tmp) / f"{run}.npz"
                np.savez(path, **{key: data[key] for key in keys})
                paths.append(path)
        return issue(study, task, paths, reference=reference)
