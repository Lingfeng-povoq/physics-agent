---
name: pdf-recover-run
description: "Continue interrupted or failed parton-distribution calculations, native NNPDF jobs or benchmark stages. Use only for unfinished work or changes invalidating outputs; do not reopen resolved deployment issues."
---

# Recover unfinished PDF work

Use [native recovery](../../../docs/native-recovery.md) to distinguish rerunning a failed stage, reconstructing predictions or exports, initializing a new fit, and restoring full training state.

Identify the actual study, run/attempt, failed stage, command, inputs, outputs and relevant bounded log excerpt. Check the supported controller/job status before touching active work.

Classify the first relevant failure: environment/assets, interface, scientific definition, numerical calculation, validation or reporting. Repair that layer without silently changing physics, statistical assumptions or frozen targets. Determine which downstream dependencies are invalidated; reuse verified unchanged evidence.

| Execution type | Recovery |
| --- | --- |
| Implemented benchmark controller | [verified resume](../../../docs/resumable-workflow.md); new attempt, evidence-based reuse |
| Native fit/job | Inspect actual checkpoint or scheduler semantics |
| Ordinary script | Rerun only the necessary unit in a fresh output location |

A saved result is not a training checkpoint. Do not fabricate resume commands, change status to force reuse or erase failed evidence. For recurrent failures, inspect new evidence before retrying. See [execution routes](../../../skills/references/execution.md#failures-and-continuation) if needed.

Verify repaired outputs and dependent checks. Record cause, repair, reused/recomputed work and final result, or the precise missing dependency. Do not make a completed scientific acceptance depend on another audit of a resolved issue.
