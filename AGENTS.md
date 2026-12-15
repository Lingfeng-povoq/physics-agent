# Project instructions

This repository provides tools and reusable workflows for parton distribution
function (PDF) research. NNPDF is the initial technical reference. The external
host supplies scientific reasoning, task decomposition and tool use.

## Start from the scientific question

- Preserve the researcher's question, selected paper or benchmark, and intended claim. Identify the observable, units, physical domain and statistical choices before selecting a tool.
- Open the matching skill directly for a specified single operation. Use `pdf-research-plan` when the study needs method selection or spans dependent operations. Conceptual and report-only requests can start from theory or existing evidence.
- Project skills live under `.agents/skills/`. Use the [index](docs/skills.md) if the host needs it. Read only the selected skill, tool contract and relevant reference sections.
- Preserve the user's delegation preferences and authorization. One host can compose the necessary steps.

## Choose the calculation

- Use the [tool routes](docs/references/execution.md#find-the-tool) to find a matching implemented operation. Read that tool's scientific contract and use the prepared environment and assets.
- When the contract does not cover the physical definition, use a matching native NNPDF or LHAPDF provider. Extend only the missing operation and validate it on a representative case.
- Use the [examples index](examples/README.md) to locate a requested case and its documentation. Keep its datasets, scales, theory and acceptance settings in the case configuration.
- Keep PDF sources, analysis backends and fitting backends separate. Follow [the architecture](docs/architecture.md). Record which interface exists, which path ran and what was independently verified.
- Keep numerical calculations and enforceable checks in code. Use skills for method choices, execution decisions and interpretation.
- Preserve the project's licensing, publication and dependency scope unless the task calls for a change.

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

## Continuous learning

After a complete research case satisfies its scientific acceptance criteria,
automatically invoke [pdf-absorb-completed-case](.agents/skills/pdf-absorb-completed-case/SKILL.md)
once per accepted case revision. Check the study record for prior absorption.
Intermediate milestones belong to their parent research case.
