---
name: pdf-recover-run
description: "Diagnoses and continues unfinished parton-distribution research calculations across project workflows, native NNPDF jobs and scientific scripts. Use for failed or interrupted stages, continuation in a new session, or changes requiring selective recomputation; accepted completed work needs no recovery."
---

# Recover an unfinished PDF calculation

## Identify the interrupted work

Resolve the intended study and attempt from the user or recorded task identity. Read its status and the failed stage's error, then a bounded relevant log excerpt. Locate actual commands, inputs, outputs and active process/job identifiers; modification time alone does not identify the intended run.

Classify the cause: environment, assets, interface, scientific inputs, numerical calculation, validation or reporting. Confirm whether the job is still active using the supported controller/scheduler; preserve work owned by another active process.

Read [execution and recovery routes](../../../skills/references/execution.md) for the interface in use. Load that controller's detailed recovery reference only when it applies.

## Repair the responsible layer

Repair the identified dependency without silently changing physics, statistical definitions or the reference target. If a method or adapter is missing, return that dependency to the study plan and implement/bind the needed capability when the task authorizes it.

Before reuse, match the relevant input, code and environment identities and check the saved outputs needed downstream. Determine the affected dependency closure. Unchanged upstream work can be reused; changed scientific inputs invalidate dependent calculations.

## Continue through a supported mechanism

- For a workflow with verified stage resumption, let its controller validate evidence and record reuse/recomputation in a new attempt.
- For a native fit or scheduled job, inspect its documented checkpoint and job semantics. A completed replica or analysis stage is not automatically a training checkpoint.
- For an ordinary script without checkpoints, rerun the necessary unit in a new output location after repair. Preserve completed independent units.

Do not fabricate a resume command, edit a status to force reuse, or remove failed evidence. If the same failure recurs, inspect new evidence before another retry. Requests for additional execution do not waive input validity.

## Deliver the continuation

Check the repaired stage and its required downstream outputs. Record the stopping point, cause, repair, reused/recomputed work and final result. Update the study record so another session can continue from files rather than reconstructing the chat.

If further work is blocked, identify the specific missing input, access or unresolved implementation. Do not reopen a resolved deployment issue after the requested scientific acceptance has already been satisfied.
