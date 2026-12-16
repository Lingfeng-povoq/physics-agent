# A lightweight PDF study record

Use this for a calculation spanning several stages or sessions. For a simple explanation or single command, keep only the information needed to answer the question. Reuse an existing suitable study record rather than creating another bookkeeping layer.

## Scientific specification

Record:

- Question and requested deliverable; researcher-selected paper/benchmark when supplied.
- Physical quantity, hadron/process, kinematic domain and units.
- Inputs varied, assumptions held fixed, comparison baseline and uncertainty/likelihood definitions.
- Sources for definitions and unresolved choices that could change the answer.
- Resource/access constraints and the relevant existing authorization.
- Acceptance criteria chosen for the claim, including the source and precision of reference values.

For a [review handoff](../../roles/protocol.md), link the task directory, request digest, actual assurance level and disposition here. Keep the original run and any unresolved warnings intact.

## Dependency plan

For each necessary step, record its inputs, method, executable route, outputs and completion check. An adequate table is:

| Step | Depends on | Method and tool | Output | Completion check | Status/evidence |
| --- | --- | --- | --- | --- | --- |
| A named scientific operation | Input identities or prior steps | Actual provider/API/adapter; unresolved work if needed | Quantities and artifact locations | Check appropriate to this step | Pending/running/completed/blocked with evidence |

This is a planning record, not an executable schema accepted by `physics-agent plan`. Translate each calculation into a supported task JSON, native runcard or callable program.

Describe tool readiness per operation: verified project adapter, upstream implementation requiring task-specific integration, or a method requiring development. These states describe the execution route; they do not redefine the user's scientific question.

## Completed case revisions

- [nn40-local50](../../examples/nn40-local50/#案例迁移) · ABSORBED 2026-12-16. The original acceptance digest identifies the revision. The repository migration links the [reusable checks](global-fit-checks.md), offline replay and evidence limits to that revision. Replaying the same ZIPs does not create a new study.

## Progress and reuse

Store the record in the study's output area, such as `study-plan.md`, when persistence is useful. Include commands, software/input identities, job/run locations, failed boundaries and links to checks; large arrays remain in their own files.

Reuse evidence when its relevant dependencies match. A changed observable, cut, PDF, theory input, covariance or calculation implementation requires revisiting dependent outputs. A change in report wording need not trigger scientific recalculation.

A stage may run more than once with different inputs. A prediction-only study need not fit anything; a report-only task can start from completed evidence. A theory explanation can finish with a derivation and citations without entering numerical stages.
