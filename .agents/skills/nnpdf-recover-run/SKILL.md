---
name: nnpdf-recover-run
description: "Diagnoses an incomplete physics-agent run and continues an eligible W+jet benchmark from verified saved state. Use for a failed native/report stage, interrupted benchmark, missing assets, version mismatch, or a new session continuing an unfinished run. Completed accepted work needs no recovery; PDF training checkpoints are outside this skill."
---

# Recover an unfinished run

## Establish the current state

1. Use the run directory supplied by the user or recorded by the last command. If several candidates remain, identify their task and status before choosing; modification time alone does not identify the intended study.
2. Run `physics-agent status "$run_dir"`. Read `workflow.json` for a benchmark or `manifest.json` for an ordinary task, then the failed stage's error and a bounded log excerpt.
3. Confirm whether work is still active. Let the controller's owner/lock checks decide eligibility; a stale-looking `running` label alone is insufficient.
4. Classify the actionable cause: environment, assets, task/interface incompatibility, calculation, native execution, acceptance or report. Repair only the responsible layer.

Read [recovery semantics](../../../docs/resumable-workflow.md) before the first resume in this checkout. Read [execution](../../../skills/references/execution.md), section “Failures and missing capabilities”, for repair routing.

## Resume an eligible benchmark

Check `physics-agent resume --help` if command support is not already established. With the existing asset cache:

```bash
physics-agent resume "$run_dir" --repository-root . --offline
```

The controller creates a new attempt, validates inputs and saved evidence, and decides which stages to reuse. Preserve the source directories. For an explicit request to repeat a stage, use a supported `--from-stage` option; it requests additional execution and cannot waive invalidation.

For an ordinary `run` without benchmark checkpoints, repair the cause and rerun the task into a new directory. For a checkout without `resume`, report the missing capability and use a new full attempt when the task and existing budget permit it, or the implemented recovery version; do not invent a resume command.

## Inspect only the changed boundary

Read the new attempt's stage decisions and final evidence. Confirm that the repaired stage and required downstream stages completed. Distinguish:

- calculation reused, native rerun;
- acceptance reused, report regenerated;
- upstream identity changed, affected stages recalculated.

Do not manually change status, fabricate a checkpoint, or remove evidence to force reuse. If one repair leaves the same unresolved cause, inspect the new evidence before another attempt; retries must have a reason.

## Deliver

Report the original stopping point, the actual repair, reused and recomputed stages, final scientific acceptance and the new run directory. If blocked, identify the specific missing input, access or implementation and preserve the useful results. A previously resolved deployment interruption does not create a new recovery task.
