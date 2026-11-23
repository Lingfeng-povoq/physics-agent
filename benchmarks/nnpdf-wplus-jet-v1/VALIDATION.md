# Benchmark definition and checker validation

Date: 2026-11-23. Evaluation level: **numerical reproduction**.
Autonomous-agent evaluation: **not performed**.

This record documents the first frozen development benchmark. The same public
example had already been used during development. It is not an unseen test.

## Identity and scope

- Benchmark: `nnpdf-wplus-jet-v1`, contract version `1.0.0`.
- Contract SHA256: `ed1506243182fd077f18ac887f3172a5219e5f9d87a322516a90689873dab64e`.
- Canonical task SHA256: `1684f8dfdcd7c1cd595ecde40188bc6645a22269130eb7406df3c1b7ea03eadd`.
- Scientific executor baseline: repository commit `4b0e64dd18e4fc1b3304b55629ce5227018646ce`.
- The scientific executor and `configs/atlas-wplus-jet.json` were unchanged.
  This revision adds a frozen benchmark, an independent checker and documentation.
- Reference: NNPDF software paper [2109.02671v1](https://arxiv.org/abs/2109.02671v1),
  Figures 3.2 and 3.3. The five numerical targets use the table's displayed
  precision. Tolerances retain the previously specified half-unit of the last
  displayed decimal, with exact agreement required for the point count.

## Actual execution

The sequence was environment diagnosis, task validation, cached-asset
verification, a fresh scientific run, a separately invoked native `validphys`
CLI run, and the new independent checker.

- Python 3.12.14, NNPDF 4.1.6, LHAPDF 6.5.6.
- NumPy 2.5.5, SciPy 1.18.1, reportengine 0.32, matplotlib 3.11.2.
- Fresh run identifier: `atlas-wplus-jet-paper-benchmark-ef1809cdf0`.
- Numerical worker: completed, exit code 0; 16 data points, 100 replicas.
- Native `validphys`: completed, exit code 0; its saved runcard, table and
  histogram were inspected by the checker.
- Independent checker: **104 of 104 checks passed**, exit code 0.

The first attempt to inspect the native CLI failed because this source-built
LHAPDF installation needed its library directory in `LD_LIBRARY_PATH`.
Configuring that path resolved the environment issue. No scientific inputs,
reference numbers or tolerances were changed in response.

## Numerical results

The following values were recomputed by the checker from saved predictions and
the experimental covariance matrix, using a linear solve for the quadratic
form rather than trusting the worker's pass flag.

| Quantity | Published table | Independently recomputed | Absolute tolerance | Result |
| --- | ---: | ---: | ---: | --- |
| central_mean | 21.33 | 21.330439601291374 | 0.005 | pass |
| npoints | 16 | 16 | 0 | pass |
| chi2_per_data | 1.333 | 1.3331524750807109 | 0.0005 | pass |
| perreplica_mean | 21.40 | 21.398028018691534 | 0.005 | pass |
| perreplica_std | 1.117 | 1.1169983178224379 | 0.0005 | pass |

The recomputed values agree with the worker and separately run native CLI to
within approximately 2.5e-14 in absolute difference. These comparisons use
rtol = atol = 1e-9, separately from the published-reference tolerances.
All 100 saved replica chi-squared values were also checked.

The checker verifies input identity, recorded source versions and hashes,
artifact completeness and hashes, PDF member semantics, the actual 16-point
mask, central data, array shapes and finiteness, covariance symmetry and
positive definiteness, and numerical consistency among the saved arrays,
summary tables and independent native result. It checks that histograms were
produced; it does not grade image pixels.

## Negative controls

Each negative control used a disposable copy of the successful run. Where an
existing file was changed, its mutable manifest checksum was updated as well,
so a scientific inconsistency could not be caught solely by the old file hash.
The frozen benchmark and checker were not modified.

| Deliberate defect | Checker outcome |
| --- | --- |
| Change `use_t0` to true | fail: executed task differs from frozen task |
| Record a different LHAPDF version | fail: scientific software version mismatch |
| Remove the covariance array | fail: required artifact/evidence missing |
| Alter the reported central chi-squared while retaining the pass flag | fail: reported value differs from independent calculation |
| Change one replica prediction | fail: PDF errors, replica chi-squared values and summary/reference comparisons disagree |
| Insert a nonfinite prediction | fail: arrays are not finite |
| Omit the independent native CLI run | fail: required evidence missing |

All seven controls returned failure as expected. They validate concrete
failure detection; they are not seven autonomous-agent benchmark trials.

## Interpretation and limits

This establishes a runnable, frozen target and tests its numerical acceptance
procedure. It reproduces five published rounded values for one data–theory
comparison using released PDF grids and precomputed theory tables.

The native CLI shares NNPDF's scientific implementation with the worker.
It is an independent invocation and interface check, not an independent QCD
calculation. The separate quadratic-form computation checks the statistics
from saved arrays, not a new hard-scattering calculation.

Full fitting, arbitrary-paper reproduction, task recovery, and clean-session
agent success rates are outside this validation. A later agent evaluation
must fix a repository commit and grader outside the evaluated agent's control,
and record its model, harness, time budget, interventions and failures.

Large assets and full run outputs remain outside version control, as required
by the project instructions. The [benchmark instructions](README.md) describe
how to regenerate the evidence and grading JSON.
