# Project execution reference

Read the needed section once per checkout/interface change. Resolve paths relative to the physics-agent repository. Keep the current interpreter and task version pins aligned.

## Capabilities and task selection

| User's task | Local implementation | Starting configuration or command |
| --- | --- | --- |
| Compare released flavour PDFs at x and Q | `pdf_compare` | `configs/nnpdf40-vs31.json` |
| One PDF against registered data and theory | `dataset_chi2` | `configs/atlas-wplus-jet.json` |
| Compare 2–4 MC PDF sets for fixed W+jet data | `dataset_compare` extension, if locally present | `configs/nnpdf-wplus-jet-pdf-comparison-v1.json` |
| Complete frozen W+jet reproduction | Benchmark controller | `physics-agent benchmark nnpdf-wplus-jet-v1` |
| Continue a prior W+jet benchmark | Recovery controller, if locally present | `physics-agent resume <workflow-directory>` |

For an unfamiliar checkout, inspect `src/physics_agent/validation/contracts.py` for accepted backends and fields and use `physics-agent --help` for commands. The multi-PDF extension and recovery controller were developed on different project revisions; detect local capabilities instead of assuming both are installed.

The multi-PDF extension was delivered from the WSL branch `wjet-pdf-comparison-v1`. Its config and `src/physics_agent/tools/dataset_compare.py` must be present and accepted by `plan`. Their absence is a missing implementation in this checkout, not a missing PDF download.

`configs/study.example.json` is a design draft. Arbitrary data ingestion, Hessian treatment, new hard-process grids, PDF fitting and training-checkpoint recovery require their own implemented and validated workflows.

## Prepare and run

1. Use the existing scientific environment. If available, the local deployment provides `artifacts/local-deployment-v1/activate.sh`. Otherwise follow [environment setup](../../docs/environment.md); do not hardcode another user's home path.
2. Run `physics-agent doctor`. Run `physics-agent plan "$task"` to validate the schema, inputs and declared work. Numerical execution checks the task's exact NNPDF/LHAPDF versions; `doctor` alone does not validate them.
3. For prepared assets, run `physics-agent prepare "$task" --assets-dir data --offline`. If it reports missing assets and the task authorizes network preparation, run the same command without `--offline`. Respect an explicit offline requirement and any download budget.
4. Run `physics-agent run "$task" --assets-dir data --runs-dir runs`. Capture its actual output directory and exit status. A benchmark uses its dedicated controller instead of manually repeating these stages.
5. Read compact status/results before detailed arrays or logs. Use the existing interpretation skill for the physics answer.

For a new research config, preserve the source example, use a new name, explicitly pin assets, and bind the declared reference target to the changed question. An unchanged paper target is not automatically valid for a different PDF or selection.

## Result entry points

| Task | First read | Targeted detail |
| --- | --- | --- |
| Any ordinary run | `manifest.json`, `result.json` | Task snapshot, `environment.json` and `asset_receipts.json` as needed |
| PDF curves | Result checks and conventions | `pdf_values.csv`, `pdf_inputs.json`, `pdf_ratio.png`, `pdf_uncertainty.png` |
| Single-PDF data chi-squared | Metrics and checks | `chi2_summary.csv`, `data_theory.csv`, `chi2_replicas.csv`, covariance and prediction arrays |
| Multi-PDF W+jet | Metrics and per-set native checks | `chi2_summary.csv`, `data_theory.csv`, `pdf_ratio.csv` and the per-set paths recorded by the result |
| Frozen benchmark | `workflow.json`, `grade.json`, `report.md` | Follow stored paths to scientific/native outputs and reused evidence |

The ordinary run emits `native-runcard.yaml` for review; that file alone does not prove native execution. The full benchmark invokes the native CLI and independent checker. The multi-PDF extension invokes per-set native comparisons internally. Preserve these distinctions in the report.

For command details, use local `--help`. Consult [benchmark stages](../../docs/benchmark-workflow.md) or [resume semantics](../../docs/resumable-workflow.md) only when that workflow is involved.

## Failures and missing capabilities

| Evidence | Action |
| --- | --- |
| Missing dependency or version mismatch | Activate or repair the intended environment; preserve task pins unless the scientific task explicitly changes |
| Missing/unverified assets | Prepare the specified assets under the task's network/budget policy |
| Unknown backend or rejected fields | Check the local contract and extension availability; do not bypass validation |
| Changed upstream interface | Inspect installed API/help and the corresponding official implementation; fix the adapter and validate the affected behavior |
| Numerical/native mismatch | Inspect arrays, units, bin ordering, member semantics and conventions before another run |
| Frozen-reference mismatch | Diagnose the declared calculation; keep reference values and tolerances fixed |
| Report-stage failure | Use verified benchmark recovery when supported; retain earlier successful evidence |

Inspect a failed stage's bounded log tail or exact error before reading a whole log. Reuse already read instructions in the same task unless the file, task or interface changed. After a context reset, reconstruct necessary state from the recorded files.

Use official NNPDF documentation and the installed source for technical questions. Consult the researcher-selected paper for definitions and fit participation. A restricted benchmark's access policy is supplied by its evaluation protocol, not by the skill.

## Upstream entry points

- [NNPDF software and examples](https://nnpdf.mi.infn.it/nnpdf-open-source-code/)
- [validphys getting started](https://docs.nnpdf.science/vp/getting-started.html)
- [validphys Python API](https://docs.nnpdf.science/vp/api.html)
- [NNPDF tutorials](https://docs.nnpdf.science/tutorials/index.html)
- [Add a validphys plot or table](https://docs.nnpdf.science/tutorials/newplottingfn.html)

Extend the independently callable scientific layer when a new task needs it; keep uncertainty definitions and numerical acceptance in code where enforceable.
