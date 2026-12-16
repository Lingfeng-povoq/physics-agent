# Execution routes for PDF research

Start with the physical definition, then choose the smallest matching implementation.
The routes below are available in the research integration checkout. Check
the installed provider and the scope of its scientific evidence.

## Find the tool

Use [native discovery](../native-execution.md) for the installed CLI and minimum assets. Check the [tutorial coverage](../nnpdf-tutorial-coverage.md) for verified inputs and limits.

Python modules below are under `physics_agent.tools`. Each linked document
contains a runnable example, input contract, output and scientific checks.

| Operation | First matching route | Verified scope / boundary |
| --- | --- | --- |
| Native PDF curves, distances, log-x slope, pp luminosity and HTML | [validphys report runcard and checks](../native-pdf-analysis.md) | Two complete replica grids, native statistics and provider tables, matched gg mass/rapidity and local resource discovery |
| Native CommonData grouping and custom figures | [validphys grouping and provider](../native-execution.md#元数据分组与-provider) | Retained point identity, full cross-group covariance and native HTML table and figure |
| Local PDF point, linear flavour combination | [lhapdf_derived.LHAPDFEnsemble.point](../pdf-derived.md#direct-lhapdf-evaluation) | f/xf, explicit PDG coefficients, full members, signed/native positivity |
| Aligned point ratio or ratio of moments | [LHAPDFEnsemble.point_ratio / moment_ratio; lhapdf_derived.divide](../pdf-derived.md#direct-lhapdf-evaluation) | Same-ensemble members, finite domains, diagnostics; integrate operands separately |
| Finite-range PDF moment study | [LHAPDFEnsemble.moment or physics-agent moments](../pdf-moments.md) | Local LHAPDF, Mellin order, convergence and tail evidence; CLI has separate task schema |
| pp parton luminosity | [LHAPDFEnsemble.luminosity; pdf_luminosity.Luminosity](../pdf-luminosity.md) | Ordered weighted pairs, independent Q, rapidity cuts, three normalizations; audited equivalent validphys kernel or explicit integration |
| Registered data and FK comparison | [nnpdf_comparison.prepare_nnpdf_dataset / compare_nnpdf_dataset](../dataset-comparison.md#compare-a-registered-nnpdf-dataset) | Real legacy/theory 200/replica comparisons, data-centred or fixed t0 experimental covariance, original point IDs and marginal subgroups |
| Publication table to native data–theory comparison | [Local CommonData, FK binding and replay](../commondata-ingestion.md) | Actual HERA neutral-current DIS points and signed percent uncertainties, with released FK and fixed t0 |
| Joint comparison of registered datasets and PDF sets | [nnpdf_joint_comparison.compare_nnpdf_datasets](../dataset-comparison.md#compare-registered-datasets-jointly) | Native joint experimental covariance, explicit source policy, dataset/variant/point keys, common fixed t0, marginal scores |
| Combine PDF and alpha_s for replicas+as | [Native bundle and component checks](../pdf-alpha-s.md) | One ordered pair of appended variation central members; validated on PDF values and gg luminosity |
| Convert ordinary MC or Hessian representations | [Native conversion runcards and readback](../pdf-representation.md) | Rank-limited MC compression, paired and symmetric Hessian sampling, real point and linear DIS checks |
| Member uncertainty, covariance/correlation, quantiles | [pdf_derived and pdf_statistics](../pdf-derived.md#statistics) | Unweighted replicas and ordinary Hessian; matching ensemble for paired quantities |
| Research handoff or second calculation | [`physics-agent roles` and `review`](../../roles/README.md) | Frozen task and response, host capability matching, policy and decision. Numerical adapters for archive covariance and HERA grid readback |
| Stored MC prediction mean and complete error columns | [PredictionBlock and score_block](../dataset-comparison.md#stored-replica-predictions) · [archived fit replay](../../examples/nn40-local50/) | Fixed metrics, separate convolution of member 0 when available, joint and process statistics, selection and publication audit |
| Already prepared data and prediction arrays | [dataset_comparison.ExperimentalData / MemberPredictions / compare_dataset](../dataset-comparison.md) | Explicit axes and fixed positive-definite covariance; caller supplies correct data identity, units and provenance |
| Registered reproduction or older CLI analysis | [registered examples](../../examples/README.md#注册任务与复现) | Exact case contract; do not transfer its pins to a new question |
| One-step Bayesian reweighting of a complete MC prior | [`pdf_reweighting.ReplicaPosterior`](../pdf-reweighting.md) | Fixed-covariance total member χ², explicit likelihood, verified native parity and synthetic-data update |
| Fixed-covariance linear Hessian profiling | [`HessianBasis` and `profile_dataset`](../pdf-profiling.md) | Explicit steps and precision, verified symmetric Hessian convolution and synthetic update; paired response tested analytically |
| Boundary PDF evolution and matching | [`prepare_operator` and `apply_operator`](../pdf-evolution.md) | Native EKO for fixed-boundary unpolarized spacelike QCD with explicit flavour schemes |
| Retrospective Future Test | [Released fit provenance, validphys report and independent replay](../pdf-future-tests.md) | Two official nested MC fits, one HERA DIS channel, common experimental covariance and full sample PDF covariance |
| External theory covariance with native fit and sampling | [Labelled user matrix and matched tests](../pdf-theory-covariance.md) | Stable cut axis, separate experimental and theoretical inputs, and fixed-matrix comparison |
| Native hyperopt and overfit diagnostic | [Dataset folds, selected run and R_O](../pdf-hyperopt.md) | Verified native objective and postfit cross-score replay on a small HERA ensemble |
| Real-data fit and native t0/preprocessing iteration | [Two-round DIS example](../pdf-fit-iteration.md) | Prepared experimental data, independent saved-weight scores, a fixed comparison covariance and native report |
| Native QED fit with one LUX iteration | [FiatLux, EKO and LHAPDF chain](../pdf-qed-fitting.md) | Scoped real photon members, photon-aware normalization and saved-weight fit checks |
| Polarized DIS fit and saved-weight recovery | [Native polarized route](../pdf-polarized-fitting.md) · [TSR replay](../native-recovery.md#极化-tsr-的适用入口) | Check the exact architecture, original seed, T3/T8 and dependent export metadata |
| Managed real-data PDF fit | [`physics-agent fit`](../fit-study.md) · [HERA study](../../examples/fit-iteration-dis/VALIDATION.md) | One experimental group, QCD, MC t0 sampling, bounded n3fit, full-pool vetoes, EKO, postfit and readback |
| Native PDF fit | [`NativeFit`](../pdf-fitting.md#python-entry-point) · [Level-0 example](../../examples/level0-hera) | Native preparation, n3fit replicas, EKO export, postfit and observable recovery within one DIS channel |
| Controlled inconsistent closure | [Native scaled uncertainties and paired Level-2 fits](../pdf-inconsistent-closure.md) | One fixed outer draw, native export/readback, distinct generation, sampling and fitting matrices |
| Noisy closure and statistics | [`closure_diagnostics`](../pdf-closure.md#array-interface) · [Level-1/2 example](../../examples/closure-hera) | Native pseudodata and fit plus independent arithmetic on stored arrays, conditional on one outer experiment |
| Method selection for PDF inference | [inference methods](inference-methods.md) and installed native workflows | Likelihood, update validity, fit and coverage design |

Use native metadata to select uncertainty representations. Grid evaluation,
luminosity and registered FK comparisons have replica and symmetric Hessian
evidence. Paired Hessian member propagation and a single linear SLAC DIS FK
are verified with a public MSHT20 grid. Joint covariance is validated on simple
PineAPPL DIS with a fixed t0 reference. Legacy theory 200 remains covered by the
single-dataset regression. The joint adapter supports simple single-file
legacy or PineAPPL FK operands, with caller-declared units and explicit
experimental source selection. Compound FK and additional covariance models
require a matching native route and case-specific validation.

The release-grid comparison in EKO 2.5.3 retains a TRN charm tolerance
failure. HERA single-channel fits leave flavour directions degenerate.
One outer noisy closure experiment gives conditional diagnostics. Coverage
requires repeated independent outer pseudodata draws.

The high-level LHAPDF interface defaults to signed PDFs; native FK comparisons
use native positivity. Check the intended prescription rather than mixing
them by habit. Do not pair independently released ensembles by index.

## Execute a matching route

Prefer an existing verified operation if its contract matches the question.
Otherwise use an appropriate upstream provider or write a minimal reusable
integration. Do not force a project wrapper onto a different physics definition,
or reimplement a working native PDF interpolator or FK convolution.

Use the prepared local environment and assets first. See [environment](../environment.md)
when setup is needed. Inspect the installed entry point and task schema, not
only an online example. Use Python for the registered comparison, PDF updates, evolution, fit and
closure interfaces above. The project CLI runs registered tasks and separate
moment tasks. Inspect the supported task schema before using these commands.

```bash
physics-agent doctor
physics-agent plan "$task"
physics-agent prepare "$task" --assets-dir data --offline
physics-agent run "$task" --assets-dir data --runs-dir runs
```

`plan` validates supported task JSON; it is not a scientific planner.
Use offline preparation with cached assets; follow the task's network/budget
policy for missing assets. The frozen benchmark has its own controller and
acceptance rules. For moments use its documented separate schema, not the
older CLI task format.

NNPDF [validphys](https://docs.nnpdf.science/vp/getting-started.html) accepts
YAML resources and actions. Inspect `validphys --help <action>` and the
[Python API](https://docs.nnpdf.science/vp/api.html) or installed source.
See [PDF/luminosity](https://docs.nnpdf.science/tutorials/plot_pdfs.html),
[data-theory](https://docs.nnpdf.science/tutorials/datthcomp.html) and
[provider](https://docs.nnpdf.science/tutorials/newplottingfn.html) tutorials.
For a PDF analysis and report, use the [tested runcard](../../examples/native-analysis/report.yml).
It runs the native graph, preserves complete member grids and generates HTML with
local figures/tables. Inspect `validphys --help <action>` for the available
definitions, and `vp-list --local-only <resource>` for local availability.
The [report guide](../native-pdf-analysis.md) explains the two distance
definitions, the Rs denominator guard and reproducing the matched 1D/2D gg test.

## Result entry points

Direct Python APIs return member-labelled observables or comparison records;
save their serialized data together with definitions, provenance and checks.
Ordinary CLI runs produce `manifest.json` and `result.json`; the registered
controller also produces `workflow.json`, `grade.json` and a report.
Native runs and custom scripts can use different file names. Record actual
commands, software/input identities, result paths, completion status and
validation. An emitted runcard is not evidence of execution. A native
cross-check with a shared kernel verifies integration, not a new independent
hard-scattering calculation.

## Failures and continuation

Locate the first relevant error and a bounded log excerpt. Fix the responsible
environment, input, method or output layer. Reuse matching evidence.
Use [`fit resume`](../fit-study.md) for fit studies. The [top-level resume command](../resumable-workflow.md) handles the frozen benchmark. Other native jobs need their own checkpoint support. See [native recovery](../native-recovery.md) for stage retries, prediction/export from saved weights and training state. A script without checkpoints reruns the affected unit.
When a joint comparison rejects an error type or point axis, inspect the native
variant definitions, source labels, cuts and FK rows. Resolve the source policy
or the input mismatch explicitly. Treat a non-positive-definite result as a
covariance issue and preserve the declared precision and selection.
Do not change scientific definitions to repair an infrastructure error.
