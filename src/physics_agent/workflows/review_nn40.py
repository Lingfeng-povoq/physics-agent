"""Coordinator side of the nn40-local50 review. Never sent to the reviewer."""

from pathlib import Path
from tempfile import TemporaryDirectory

from physics_agent.workflows.handoff import issue


def _project(scores):
    result = {}
    for kind, total in scores["totals"].items():
        rows = scores["experiments"][kind]
        result[kind] = {
            "blocks": {
                r["identity"]: {k: r[k] for k in ("n", "chi2", "zero_cross_process_chi2", "delta_chi2")}
                for r in rows
            },
            "groups": {k: {"n": row["n"], "chi2": row["chi2"]} for k, row in total["groups"].items()},
            "total": {
                k: total[k]
                for k in ("n", "per_point", "process_weighted", "zero_cross_process", "delta_chi2")
            },
        }
    return result


def prepare(study, name, archive, supplement, *, minimum="self", allow_general=False):
    from physics_agent.tools.review_runtime import limit_blas
    from physics_agent.validation import nn40_archive as case
    from physics_agent.validation.nn40_release import audit_release

    task = {
        "id": name,
        "parent_id": case.CASE,
        "coordinator": "coordinator",
        "role": "statistics",
        "required": ["audit_axes", "solve_covariance"],
        "minimum": minimum,
        "max_attempts": 2,
        "allow_general": allow_general,
        "question": (
            "Does the point-weighted process statistic recover the full chi-squared per retained point? "
            "Use unfluctuated D and stored native replica-mean T, casting to float64 before subtraction. "
            f"Compare C_exp and fixed C_t0 ({case.T0}) on the same predictions. "
            "Each NPZ is an independent experiment block under the archived model. "
            "point_id indexes D, T, process and both axes of each covariance in the same order."
        ),
        "deliverable": (
            "Report full, process-marginal and cross-process-zeroed results for both prescriptions, "
            "with counts, signed block shifts, largest contribution, any negative contributions and interpretation."
        ),
        "stop": "One calculation per attempt. Stop on axis conflicts, non-positive covariance or evidence against block independence.",
    }
    with case.open_case(archive, supplement) as (base, extra, _), TemporaryDirectory() as tmp:
        release, _, _ = audit_release(base)
        with limit_blas():
            scores, _ = case.replay_scores(base, extra, release["selection"]["selected"])
        paths = list(case.review_inputs(base, Path(tmp)))
        return issue(study, task, paths, reference=_project(scores))
