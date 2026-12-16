"""Static fit-study validation. Native content and resources are checked at run time."""

import math
import re
from pathlib import Path

from physics_agent.state.records import sha256
from physics_agent.workflows.recovery import read_json


def _keys(value, fields):
    if not isinstance(value, dict) or set(value) != set(fields.split()):
        raise ValueError(f"expected exactly {fields}")


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def validate(study, card):
    _keys(study, "schema purpose name runcard sha256 backend theory t0 pool veto resources")
    if study["schema"] != "fit-study/v1" or study["backend"] != "nnpdf-4.1.6":
        raise ValueError("unsupported study schema or backend")
    if (
        not isinstance(study["purpose"], str)
        or not study["purpose"].strip()
        or not re.fullmatch(r"[A-Za-z0-9_-]+", study["name"])
    ):
        raise ValueError("invalid purpose or fit name")
    if (
        not re.fullmatch(r"[A-Za-z0-9_.+-]+", study["t0"])
        or study["name"] == study["t0"]
        or study["name"] in {"pdfsets", "pretrain", "attempts"}
    ):
        raise ValueError("invalid or colliding set name")
    theory = study["theory"]
    _keys(theory, "ID PTO alphas")
    if (
        type(theory["ID"]) is not int
        or theory["ID"] <= 0
        or type(theory["PTO"]) is not int
        or theory["PTO"] not in range(4)
        or not _positive(theory["alphas"])
    ):
        raise ValueError("invalid theory declaration")
    _keys(study["veto"], "chi2_nsigma arclength_nsigma integrability")
    if not all(map(_positive, study["veto"].values())):
        raise ValueError("invalid veto threshold")
    pool, resources = study["pool"], study["resources"]
    _keys(pool, "minimum initial maximum")
    _keys(resources, "workers worker_rss_mib stage_seconds training_retries")
    if (
        any(
            type(v) is not int or v < 1
            for v in [
                *pool.values(),
                resources["workers"],
                resources["worker_rss_mib"],
                resources["stage_seconds"],
            ]
        )
        or resources["workers"] > min(resources["worker_rss_mib"], pool["maximum"])
        or not pool["minimum"] <= pool["initial"] <= pool["maximum"]
        or type(resources["training_retries"]) is not int
        or resources["training_retries"] < 0
    ):
        raise ValueError("invalid candidate pool or resource budget")
    if sha256(card) != study["sha256"]:
        raise ValueError("runcard digest mismatch")


def plan(path):
    path = Path(path).resolve(strict=True)
    study = read_json(path)
    card = (path.parent / study["runcard"]).resolve(strict=True)
    validate(study, card)
    return {
        "study": study,
        "source": str(card),
        "status": "planned",
        "native_inputs": "unchecked",
        "candidate_order": "1..maximum",
        "selection": "joint native veto, retain all passing in native directory order",
        "training_worker_rss_mib": study["resources"]["worker_rss_mib"] // study["resources"]["workers"],
    }
