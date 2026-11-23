---
name: nnpdf-reproduce-benchmark
description: "Executes and assesses the frozen nnpdf-wplus-jet-v1 numerical reproduction in physics-agent. Use when asked to reproduce its specified NNPDF software-paper target, run the frozen benchmark, or check its complete acceptance. A new PDF comparison uses nnpdf-compare-data; continuation of a failed attempt uses nnpdf-recover-run."
---

# Reproduce the frozen W+jet benchmark

## Read the contract

Work from the repository root. Read `benchmarks/nnpdf-wplus-jet-v1/README.md` and `contract.json` once for this task. They define the target, physical inputs and acceptance criteria. Preserve the contract, input pins, checker and frozen scientific config.

Use the paper selected by the researcher. Record the agreed access policy for a host evaluation; ordinary documented reproduction may consult the paper and NNPDF documentation. Reference numbers remain acceptance evidence: generate the actual predictions and saved arrays through the scientific backend.

Read [execution](../../../skills/references/execution.md) if the environment or local CLI is unfamiliar. Detailed stage semantics are in [benchmark workflow](../../../docs/benchmark-workflow.md).

## Run

For a new attempt with prepared assets:

```bash
physics-agent benchmark nnpdf-wplus-jet-v1 \
  --repository-root . --assets-dir data --runs-dir runs --offline
```

For a missing cache, follow the preparation policy in the execution reference. If the user asks to continue an existing incomplete attempt, use `nnpdf-recover-run` before launching another full run.

## Assess the evidence

Take the workflow directory from the command output. Read `workflow.json`, `grade.json` and `report.md`; follow their recorded paths to the calculation and native outputs.

Require the controller's complete acceptance:

- The seven stages—task, environment, assets, calculation, native, acceptance and report—completed.
- The independent checker passed, including each frozen published-reference check.
- Evidence belongs to the selected task and to the recorded calculation/native runs.
- Reused stages are identified as reused; their source directories remain available.

A low-level `run` output does not establish complete benchmark acceptance. If a stage fails, preserve the evidence and use the recovery skill; change the responsible implementation or resource instead of loosening the scientific target.

## Deliver

State the target, measured quantities, comparison with the contract, completion status and evidence paths. Describe the scope as a specified analysis using released PDFs. Report host autonomy only when a separate fresh host-session evaluation was actually performed. Once the requested acceptance is complete, move to the next authorized research task.
