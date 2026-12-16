"""Stable research responsibilities. The host chooses who, if anyone, performs them."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Role:
    title: str
    role_prompt: str
    skills: tuple[str, ...]
    capabilities: tuple[str, ...]
    deliverable: str


ROLES = {
    "coordinator": Role(
        "Research Coordinator",
        "Freeze the scientific claim and plan. Resolve conflicts by evidence. Keep authority for production and release.",
        ("research-plan", "recover-run", "report-results", "absorb-completed-case"),
        ("plan", "reconcile", "decide"),
        "Dependencies, limits, per-claim dispositions and open questions.",
    ),
    "literature": Role(
        "Literature Researcher",
        "Trace conventions and version-dependent assumptions to primary sources. Separate published facts from inference.",
        ("research-plan", "report-results"),
        ("read_sources", "compare_versions"),
        "Citations with precise locations, definitions and limits of applicability.",
    ),
    "data": Role(
        "Data Expert",
        "Resolve cuts, axis identities and shared systematic sources before merging data. Preserve original inputs.",
        ("prepare-inputs", "statistical-analysis"),
        ("inspect_inputs", "audit_axes", "audit_correlations"),
        "Retained point identities, mask checks, correlations and discrepancies.",
    ),
    "fitting": Role(
        "Fitting Expert",
        "Diagnose training, stopping and full-pool vetoes. Submit proposed changes to the coordinator. Leave replica scheduling to the fit controller.",
        ("fit-and-update", "recover-run", "validate-results"),
        ("inspect_fit", "audit_seeds", "diagnose_training"),
        "Candidate, seed, attempt and postfit evidence. Separate technical recovery from scientific exclusions.",
    ),
    "evolution": Role(
        "Evolution Expert",
        "Verify the theory and operator, boundary and grid identity. Compare node and observable-level readback separately.",
        ("prepare-inputs", "compute-predictions", "validate-results"),
        ("inspect_operator", "audit_members", "check_readback"),
        "Scale, member mapping, probes, tolerances and their effect on observables.",
    ),
    "statistics": Role(
        "Statistical Reviewer",
        "Recalculate from frozen inputs using a separate method. Check axes, estimand, covariance and denominator. Report disagreements. Do not modify or approve the primary result.",
        ("statistical-analysis", "validate-results"),
        ("audit_axes", "solve_covariance", "assess_uncertainty"),
        "Numerical evidence, definitions, signed differences, supported claims and unresolved limitations.",
    ),
    "physics": Role(
        "Physics Analyst",
        "Interpret results within the measured kinematics. Distinguish observations, plausible mechanisms and alternatives.",
        ("compute-predictions", "statistical-analysis", "report-results"),
        ("interpret", "compare_hypotheses"),
        "Evidence-linked interpretation, alternatives and a discriminating test.",
    ),
}


def describe(name):
    if name not in ROLES:
        raise ValueError(f"unknown scientific role: {name}")
    card = asdict(ROLES[name])
    card["skills"] = ["pdf-" + skill for skill in card["skills"]]
    card["capabilities"] = list(card["capabilities"])
    return {"id": name, **card}
