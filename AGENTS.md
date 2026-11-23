# Project instructions

This repository supplies an executable parton distribution function (PDF)
research toolkit for an external agent harness. NNPDF is the technical reference.
Keep numerical tools independently callable; the host supplies natural-language
reasoning. Released PDF analysis does not imply a reproduced fit.

## Scope and implementation

- Keep changes within the user's requested scope and follow `docs/architecture.md`.
- Separate PDF sources, analysis backends and fitting backends. Implement and validate a missing capability before claiming it exists.
- Reuse upstream APIs, CLIs and runcards. Record exact software/data versions and the physical conventions that affect the result.
- Keep numerical calculations and enforceable validation in code; keep procedural decisions in skills and references.
- Keep secrets, large/private assets and ordinary run outputs out of version control. Follow the group's sharing rules for internal inputs and derived results.
- Do not choose a license, publish a package or introduce a domain dependency without a task that calls for it.
- Apply the user's existing delegation preferences. These skills work with one host and do not require subagents.

## Select the relevant skill

Skills are repository-scoped under `.agents/skills/`. Load only the skill
matching the current task, plus a supporting skill when its work is needed.
A host without native skill discovery can read the selected `SKILL.md` directly.

| Task | Skill |
| --- | --- |
| Released PDF flavour curves, ratios, uncertainty bands | [nnpdf-compare-pdfs](.agents/skills/nnpdf-compare-pdfs/SKILL.md) |
| Data-theory predictions, cross-section PDF dependence, chi-squared | [nnpdf-compare-data](.agents/skills/nnpdf-compare-data/SKILL.md) |
| Frozen `nnpdf-wplus-jet-v1` reproduction | [nnpdf-reproduce-benchmark](.agents/skills/nnpdf-reproduce-benchmark/SKILL.md) |
| An unresolved failure or continuation of an unfinished run | [nnpdf-recover-run](.agents/skills/nnpdf-recover-run/SKILL.md) |
| Interpretation/report from existing results | [nnpdf-report-results](.agents/skills/nnpdf-report-results/SKILL.md) |

Use `docs/agent-workflow.md` for detailed general workflow questions. Task
configs and the local validation contract define implemented capabilities.
Check local command/backend availability when moving between project revisions.

## Research contract

- Establish the scientific question, researcher-selected reference target, inputs and acceptance criteria before computing.
- Execute the real CLI and inspect its actual outputs. `plan` validates a structured task; it does not calculate predictions.
- Preserve PDF member semantics, units, flavour/scale conventions, dataset variant, theory settings, cuts and covariance prescription.
- Preserve source examples when making a changed study; use a separately named task with applicable reference checks.
- Distinguish program completion, numerical checks, published-reference acceptance and host autonomy. `not_assessed` is not passed reproduction.
- Resolve failures from recorded evidence. Keep earlier attempts and inspect the responsible stage before retrying.
- Stop extra recalculation when the requested acceptance is satisfied. A resolved deployment interruption does not block the next research task.
- Keep fitting, training recovery and arbitrary new-process calculations explicitly outside current claims until implemented.

## Frozen benchmark and recovery

The contract, pins, task identity, tolerances and checker under
`benchmarks/nnpdf-wplus-jet-v1/` are frozen. Preserve the frozen scientific config.
Use the complete benchmark controller and its independent checker/native output
for acceptance; an ordinary `run` alone is insufficient.

Use supported `resume` for an eligible incomplete benchmark. Let the controller
validate fingerprints and evidence, create a new attempt, and decide stage reuse.
Retain referenced source directories. Never edit state or bypass invalidation to
force reuse. Stage resumption is distinct from a PDF training checkpoint.

A new Python process is not a fresh LLM session. Autonomous-agent evaluation
requires a separate host-session test; examples and static skill validation do
not establish an autonomous completion rate.
