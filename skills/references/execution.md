# Execution routes for PDF research

Start with the physical definition, then choose the smallest matching implementation.
The table describes the integrated 2.3 baseline, not a restriction on what the
researcher may ask. Check the actual checkout and installed software.

## Find the tool

Python modules below are under `physics_agent.tools`. Each linked document
contains a runnable example, input contract, output and scientific checks.

| Operation | First matching route | Verified scope / boundary |
| --- | --- | --- |
| Local PDF point, linear flavour combination | [lhapdf_derived.LHAPDFEnsemble.point](../../docs/pdf-derived.md#direct-lhapdf-evaluation) | f/xf, explicit PDG coefficients, full members, signed/native positivity |
| Aligned point ratio or ratio of moments | [LHAPDFEnsemble.point_ratio / moment_ratio; lhapdf_derived.divide](../../docs/pdf-derived.md#direct-lhapdf-evaluation) | Same-ensemble members, finite domains, diagnostics; integrate operands separately |
| Finite-range PDF moment study | [LHAPDFEnsemble.moment or physics-agent moments](../../docs/pdf-moments.md) | Local LHAPDF, Mellin order, convergence and tail evidence; CLI has separate task schema |
| pp parton luminosity | [LHAPDFEnsemble.luminosity; pdf_luminosity.Luminosity](../../docs/pdf-luminosity.md) | Ordered weighted pairs, independent Q, rapidity cuts, three normalizations; audited equivalent validphys kernel or explicit integration |
| Registered data and FK comparison | [nnpdf_comparison.prepare_nnpdf_dataset / compare_nnpdf_dataset](../../docs/dataset-comparison.md#compare-a-registered-nnpdf-dataset) | Real legacy/theory 200/replica comparisons, data-centred or fixed t0 experimental covariance, original point IDs and marginal subgroups |
| Member uncertainty, covariance/correlation, quantiles | [pdf_derived and pdf_statistics](../../docs/pdf-derived.md#statistics) | Unweighted replicas and ordinary Hessian; matching ensemble for paired quantities |
| Already prepared data and prediction arrays | [dataset_comparison.ExperimentalData / MemberPredictions / compare_dataset](../../docs/dataset-comparison.md) | Explicit axes and fixed positive-definite covariance; caller supplies correct data identity, units and provenance |
| Registered reproduction or older CLI analysis | [case profiles](../cases/README.md) | Exact case contract; do not transfer its pins to a new question |
| One-step Bayesian reweighting of a complete MC prior | [`pdf_reweighting.ReplicaPosterior`](../../docs/pdf-reweighting.md) | Fixed-covariance total member χ², explicit likelihood, verified native parity and synthetic-data update |
| Fixed-covariance linear Hessian profiling | [`HessianBasis` and `profile_dataset`](../../docs/pdf-profiling.md) | Explicit steps and precision, verified symmetric Hessian convolution and synthetic update; paired response tested analytically |
| Boundary PDF evolution and matching | [`prepare_operator` and `apply_operator`](../../docs/pdf-evolution.md) | Native EKO for fixed-boundary unpolarized spacelike QCD with explicit flavour schemes |
| Native PDF fit and closure | [`NativeFit`](../../docs/pdf-fitting.md) | Native runcards, n3fit replicas, EKO export and postfit with an independently checked Level-0 example |
| Fit | [inference methods](inference-methods.md) and installed native workflows | Method references and native entry points |

Use native metadata to select uncertainty representations. Grid evaluation and
luminosity have real replica and symmetric Hessian checks; paired Hessian
propagation has analytic tests, not a real paired-grid demonstration.
Registered FK comparisons now also have symmetric Hessian evidence for
legacy W+jet theory 200. Real paired Hessian convolutions, PineAPPL, compound
FK and other theory IDs or variants remain unverified here. Input unit in the
registered adapter is an explicit caller declaration. These boundaries do not
prevent a new authorized native or extended calculation; verify that path.

The high-level LHAPDF interface defaults to signed PDFs; native FK comparisons
use native positivity. Check the intended prescription rather than mixing
them by habit. Do not pair independently released ensembles by index.

## Execute a matching route

Prefer an existing verified operation if its contract matches the question.
Otherwise use an appropriate upstream provider or write a minimal reusable
integration. Do not force a project wrapper onto a different physics definition,
or reimplement a working native PDF interpolator or FK convolution.

Use the prepared local environment and assets first. See [environment](../../docs/environment.md)
when setup is needed. Inspect the installed entry point and task schema, not
only an online example. Example commands for the older registered CLI:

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
For a differential mass–rapidity surface, inspect
`validphys --help lumigrid2d` and `validphys.pdfgrids.lumigrid2d`.
Check its native channel, Q=M and nonnegative rapidity-grid convention
against the requested definition. Use the study's definitions and verify a
small case before extending or running it at scale.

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
The project's [resume mechanism](../../docs/resumable-workflow.md) applies
only to its implemented benchmark controller. A native fit/job needs its own
checkpoint/job support; a script without checkpoints reruns the affected unit.
Do not change scientific definitions to repair an infrastructure error.
