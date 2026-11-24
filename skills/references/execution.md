# Execution routes for PDF research

Choose an implementation after defining the scientific operation. Resolve local paths from the repository and selected study; inspect the installed version for unfamiliar interfaces.

## Choose the route

| Route | When it fits | Action |
| --- | --- | --- |
| Project adapter | Its input/physics contract covers the requested operation | Use its CLI, state and numerical checks |
| Native NNPDF/LHAPDF | An upstream provider, API or runcard performs the operation | Bind the task's inputs, run it, and save equivalent provenance and checks |
| New integration or method | Existing interfaces do not cover the request | Define the missing operation, implement the smallest reusable component and validate it before the full calculation |

Do not turn a missing project config into a claim that the scientific task cannot be performed. Conversely, an upstream tutorial is not evidence that the local integration has already been executed successfully.

## Existing project adapter

Inspect the chosen operation's contract and local `--help` for actual support. The original `plan / prepare / run` adapters in `src/physics_agent/validation/contracts.py` accept Monte Carlo sets; their restriction is not a general restriction on PDF research.

```bash
physics-agent doctor
physics-agent plan "$task"
physics-agent prepare "$task" --assets-dir data --offline
physics-agent run "$task" --assets-dir data --runs-dir runs
```

`plan` validates the adapter config; scientific problem decomposition happens in the host. `doctor` checks dependency availability, while task execution enforces its version requirements. Use the existing scientific environment or the [environment guide](../../docs/environment.md).

For prepared assets, use offline preparation. For missing assets, follow the study's network/budget policy and omit `--offline` when online preparation is authorized. Do not change scientific inputs to repair an installation or download problem.

The available adapter profiles, actual example configs and specialized controller commands are in [case profiles](../cases/README.md). Read only a profile matching the study. The optional multi-PDF extension exists on a different working branch; detect its config and backend locally.

For finite-range moments, the separate `physics-agent moments <task.json> --pdf-path <local-root> --output <new-directory>` operation supports complete replica, symmetric-Hessian and paired-Hessian sets. Its [contract and outputs](../../docs/pdf-moments.md) include member integrals, quadrature comparisons and explicit range/tail diagnostics. It requires local LHAPDF grids, has its own schema and does not run a fit. Use its saved observables with `tools.pdf_statistics.summarize_members` when the statistical prescription matches the research question.

## Native and extended calculations

NNPDF's [validphys workflow](https://docs.nnpdf.science/vp/getting-started.html) accepts resources and actions in a YAML runcard. Use `validphys --help` or `validphys --help <action>` to inspect supported inputs, then run `validphys <runcard.yaml>`. The [Python API](https://docs.nnpdf.science/vp/api.html) supports analyses needing access to returned objects.

Select a provider by the requested quantity, using the [tutorial index](https://docs.nnpdf.science/tutorials/index.html), installed source and action help. Relevant entry points include [PDFs and luminosities](https://docs.nnpdf.science/tutorials/plot_pdfs.html), [data-theory comparisons](https://docs.nnpdf.science/tutorials/datthcomp.html) and [new plotting/table providers](https://docs.nnpdf.science/tutorials/newplottingfn.html). Do not copy example physics settings as task defaults.

Use native fitting/update workflows for inference; detailed method pointers belong in the inference reference. Check real dependencies, CPU/GPU needs and execution limits before production. Preserve upstream consistency checks.

When a reusable operation is missing, implement it in the appropriate scientific layer or a replayable study program. Keep numerical checks in code when enforceable. A new script need not pretend to emit the project CLI's schema; record how its outputs map to the scientific quantities and checks.

## Result entry points

Project ordinary runs provide `manifest.json` and `result.json`; follow their paths to task snapshots, input receipts, arrays, tables and plots. The registered controller adds `workflow.json`, `grade.json` and a report. Native NNPDF outputs and new programs may use different names: record actual paths and meanings in the study record.

Record input/version identity, exact configuration or script, executed command, return status, outputs and validation evidence. An emitted native runcard alone is not a completed native cross-check. Identify shared numerical implementations when claiming independence.

## Failures and continuation

Locate the first relevant failure and inspect its bounded log excerpt. Distinguish environment/assets, API mismatch, scientific input incompatibility, numerical problems and reference disagreement. Keep prior attempts and reuse already read instructions when unchanged.

The project's `resume` applies to its implemented benchmark workflow; consult [its semantics](../../docs/resumable-workflow.md) only for that controller. Native fits and external jobs require their own supported checkpoint/job mechanisms. Ordinary scripts without resumable stages rerun the needed unit after repair.

If a dependency is missing, prepare it, bind an upstream implementation, or develop the needed component within the authorized task. Stop only at a concrete unresolved scientific choice, missing resource/access or method that cannot currently be completed; state that boundary precisely.
