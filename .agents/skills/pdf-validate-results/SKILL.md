---
name: pdf-validate-results
description: "Validates numerical and physical claims in parton-distribution studies, including reproduction of a researcher-specified paper or benchmark. Use for cross-checks, convergence tests, consistency checks, fit validation and acceptance against a defined target, without binding validation to one process or dataset."
---

# Validate PDF research results

## Define what must be established

Take the requested claim, task settings and actual outputs. Separate software completion, numerical accuracy, physical consistency, agreement with a reference, and autonomous-host performance. Select checks that can establish the requested claim; no fixed process-specific checklist applies to every study.

For reproduction, read the researcher's chosen paper/contract and identify the exact quantities, input conventions, reference source and tolerances. Preserve frozen definitions. If only a plotted curve is available, include digitization and rounding limits rather than claiming unavailable exact precision.

Use [physics conventions](../../../skills/references/physics-conventions.md) to identify relevant distinctions and [execution routes](../../../skills/references/execution.md) to locate implemented checkers. A registered benchmark may supply a specialized controller; its case-specific requirements stay in its contract/profile.

## Check at the necessary levels

1. Confirm inputs, units, flavours, member/point ordering, cuts and theory settings match the claim. Reuse existing verified evidence when its dependencies remain unchanged.
2. For a new numerical method, assess representative values, precision/convergence and an independent identity or calculation where available.
3. For physical consistency, choose applicable limits, sum rules, scale behaviour or constraints. State integration domains and tails; use positivity conditions appropriate to the scheme and quantity.
4. For statistical or fitting claims, inspect the likelihood/error prescription and the relevant uncertainty, stability, closure or predictive checks.
5. For a reference comparison, compute differences with the stated normalization and tolerance. Diagnose mismatches before changing any scientific assumption.

A separate command using the same convolution is an integration cross-check, not an independent perturbative calculation. File existence or an emitted runcard does not establish that a calculation ran.

## Resolve findings

Trace a failed check to the responsible input, implementation or assumption. Recompute affected outputs after a justified correction; preserve the earlier evidence. Do not change a frozen target to obtain a pass. Record a legitimate new scientific specification as a new analysis.

If the method cannot support the intended claim, identify the missing check or required extension and carry out the relevant work when authorized. Do not convert an unassessed target into a successful reproduction.

## Deliver and stop

Provide a compact claim/check/result table with evidence locations and material limitations. Follow a supplied acceptance contract when one exists. Stop additional checking when the requested claim is adequately supported; completed numerical acceptance alone does not establish fresh-session agent autonomy.
