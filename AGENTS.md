# Project instructions

This repository provides tools and reusable workflows for parton distribution
function (PDF) research. NNPDF is the initial technical reference. The external
host supplies scientific reasoning, task decomposition and tool use.

## Start from the scientific question

- Preserve the researcher's question, selected paper/benchmark and intended claim.
- Decompose new studies into the necessary scientific operations; do not fit an unfamiliar question to an existing example.
- For a new multi-stage study, use `pdf-research-plan`. For an identified single stage, use its skill directly. Entries are in `.agents/skills/`; the [index](skills/README.md) also supports hosts without native discovery.
- Load only relevant skills and reference sections. Conceptual questions need no numerical pipeline; report-only requests can use existing outputs.
- Preserve the user's existing delegation preferences and authorization. These workflows do not require subagents.

## Methods, tools and cases

- Skills describe reusable decisions and input/output requirements. Specific datasets, sets, scales, cuts, theory IDs and reference tolerances belong in study configs and case contracts.
- A project adapter's current limitations do not define the scope of PDF research. Use a matching adapter, a native NNPDF API/runcard, or develop the required independently callable component.
- When developing a capability, define its method, inputs, outputs and meaningful numerical checks. Distinguish written guidance, available implementation and completed scientific validation.
- Keep PDF sources, prediction/analysis backends and fitting backends separate. Follow `docs/architecture.md`; a grid/evaluator alone is not a fitting program.
- Keep calculations and enforceable checks in code. Use skills for method choices, execution decisions and interpretation.
- Do not choose a license, publish a package or introduce an unrelated dependency without a task that calls for it.

## Scientific execution

- Resolve physical and statistical definitions before computing: quantities/units, hadron/flavours, scales, theory, member/error semantics, data selection and covariance/likelihood.
- Reuse suitable upstream interfaces. Record exact inputs, software, configurations, commands and actual output locations.
- Preserve examples when creating a changed study. Use reference checks only when applicable to its inputs and claim.
- Inspect actual results. The project `plan` command validates a config; it does not perform physical planning or numerical prediction.
- Keep prior attempts, diagnose the responsible failure, and recompute only affected dependencies where supported. Use the actual controller or native checkpoint semantics.
- Continue useful authorized work when an adapter is missing. Identify concrete missing data, access or an unresolved method if further progress is blocked.
- Stop extra recalculation once the requested question and acceptance are satisfied. Resolved deployment interruptions do not become new prerequisites.

## Evidence and sharing

- Preserve frozen benchmark definitions, input pins, scientific configs, tolerances and checkers under `benchmarks/`. Follow the selected contract's complete controller/checks where provided.
- Separate execution success, numerical/physical checks, reference reproduction and host autonomy. Unassessed targets are not passed reproductions.
- A native cross-check sharing the calculation's implementation is not an independent perturbative calculation. A new process is not a fresh LLM-session evaluation.
- Keep private assets, secrets, large datasets and ordinary run outputs out of version control. Apply group sharing rules to internal inputs and derived outputs.
- Report measured results, inferences and missing evidence distinctly. Do not claim an unexecuted fit, update or generalized workflow has passed scientific validation.
