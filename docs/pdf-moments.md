# Member-resolved PDF moments

`physics-agent moments` evaluates finite-range moments using **locally installed LHAPDF grids**. It covers flavour combinations, momentum fractions, truncated moments and sum-rule diagnostics. It does not fit PDFs, evolve a new ensemble, choose a scientific question or assume a universal sum-rule tolerance.

The reusable code is in `tools/pdf_moments.py`, `tools/pdf_statistics.py` and `workflows/moments.py` under `src/physics_agent/`. The existing validphys backends and their frozen statistical conventions are separate.

## Definition and numerical method

For user-specified real order n, coefficients c_i and scale Q in GeV:

\[
M^{(n)}(Q;a,b)=\int_a^b dx\,x^{n-1}\sum_i c_i f_i(x,Q),\qquad 0<a<b\leq1.
\]

LHAPDF's `xfxQ` supplies **xf**, so the dx integrand is `x**(n-2) * sum(c_i*xfxQ(i,x,Q))`. With t=log(x), multiply by an additional x. The calculation never evaluates x=0 and does not label a finite-range answer as an exact integral over [0,1]. A small omitted endpoint contribution requires separate scientific evidence; convergence of quadrature cannot establish it.

The main quadrature uses eight-point Gauss integration in log(x), split at actual LHAPDF x nodes, requested cutoffs and a configurable logarithmic mesh. Four-point Gauss integration and composite Simpson integration in x provide two convergence comparisons. Checks retain both global shifts and the sum of absolute segment discrepancies, plus changes in the propagated central values and PDF errors. These are numerical error diagnostics, not rigorous bounds. All variants share LHAPDF's native interpolation and extrapolation.

The operation uses every member, including member 0. It never renormalizes a member, discards an outlier or replaces an unsupported flavour with zero. `flavours: "all"` uses the actual flavour list of each loaded member; it is appropriate for total momentum only when that list covers the physics being tested.

## Run

Use an environment providing the `lhapdf` Python module and an editable installation of this repository. This operation does not require validphys, SciPy or NumPy. The full-project `doctor` checks additional dependencies for other operations.

```bash
physics-agent moments study/moments.json \
  --pdf-path data/pdfsets \
  --output runs/my-moments-attempt-01
```

The output directory must be new. `--pdf-path` names a local directory containing PDF-set subdirectories and can be repeated. Native search paths follow the explicit paths. Missing sets fail with an actionable error; this command never downloads grids or changes the environment. Use a fresh CLI process after changing PDF search roots: LHAPDF caches set metadata within a process. The controller is synchronous and has no automatic resume; rerun into a new directory after repair.

## Task contract

Use a separate moment JSON, not the existing `plan / prepare / run` task schema. Unknown keys are rejected. [The photon regression configuration](../configs/photon-moments-v1.json) is a concrete example, with its own scientific settings and runtime pin; those settings are not defaults for other research.

| Field | Meaning |
| --- | --- |
| `schema_version`, `name` | Version 1 and study identifier |
| `pdf_sets` | Objects containing local `name` and pinned integer `data_version` |
| `moments` | Distinct named operations, each associated with one declared PDF set |
| Moment `flavours` | PDG-ID to coefficient object, e.g. `{"2": 1, "-2": -1}`, or `"all"`; use 21 for the gluon |
| Moment `order`, `scales_GeV` | Mellin order and explicit positive Q values; no Q extrapolation |
| Moment `x_min`, `x_max` | Requested finite integration interval |
| Moment `extrapolation` | `"error"` rejects x outside the grid; `"native"` explicitly allows the provider's continuation |
| Moment `cutoffs` | Internal lower limits at which additional truncated integrals are retained |
| Optional moment `tail_budget` | Absolute budget for differences upon removing grid-external regions or raising the lower cutoff; applied to the ensemble centre, error and largest member shift |
| Optional moment `physical_check` | `target` and absolute `atol`, tested against the ensemble centre and each member separately |
| `numerics` | `absolute_tolerance`, `relative_tolerance`, `panels_per_decade` and even `linear_panels`; tolerance is absolute + relative × magnitude |
| `statistics` | Explicit `replica_ddof` (0 or 1) and `confidence_level` in percent |
| `positivity` | `"native"` keeps the provider setting; `"signed"` disables forcing before the first evaluation of each new member |
| Optional `lhapdf_version` | Exact required library version; actual version is always recorded |

The regression's `tail_budget=1e-7` and sum-rule `atol=5e-4` belong to that study. A tail-check failure does not prove an incorrect interpolation, and a tail-check pass does not bound the uncomputed region below `x_min`. Native continuation is a model choice, not an uncertainty estimate.

## Statistical conventions

Error representation is read from the set's metadata; it is not guessed from its name or number of members.

- **Replicas:** centre = mean of members 1..N; PDF spread = standard deviation with the declared ddof. Member 0 is separately retained. This is not the standard error of the mean. This tool reports a one-standard-deviation spread; it rejects other requested replica confidence levels rather than silently treating a possibly non-Gaussian distribution as Gaussian.
- **Symmetric Hessian:** centre = member 0; quadrature of member displacements. All supplied error members participate.
- **Paired Hessian:** ordered +/- eigenvectors; asymmetric master formulas and the symmetric half-difference formula. Hessian confidence-level conversions follow the Gaussian LHAPDF convention.

Compound/custom error prescriptions and weighted replica ensembles require their own implementation. For supported conventions, propagated statistics are compared with native `PDFSet.uncertainty`; the ddof=0 replica variant is explicitly marked inapplicable to that native ddof=1 comparison. A standard deviation is not automatically a probability interval.

For derived observables, retain the common member identity throughout the transformation and only then call `summarize_members`. Matching member numbers in independent sets do not define a joint distribution. The function checks representation and finite values; callers using it directly must supply the complete correctly ordered ensemble.

## Outputs and interpretation

| File | Contents |
| --- | --- |
| `task.json` | Exact task snapshot |
| `inputs.json` | Actual software versions, grid and configuration hashes, member bounds, flavour lists and positivity/interpolation settings |
| `members.csv` | Every member integral, alternate quadratures, grid-internal/external contributions and cutoff values |
| `summary.json` | Propagated central/member-0 values and uncertainties for each PDF, operation and scale, including numerical/truncation variants |
| `diagnostics.json` | Numerical comparisons, native-statistics agreement, requested tail and physical checks, and failed member IDs |
| `manifest.json` | Execution state, source hashes, task identity and output hashes |
| `error.json` | Present when execution fails or a handled interruption occurs |

All moment values are dimensionless in the conventional PDF normalization. Multiply a momentum fraction by 100 to express it in percent; do not confuse fraction tolerances with percentage-point tolerances.

Exit **0** means calculation completed and every requested check passed. Exit **3** means calculation completed but a requested check failed; the evidence remains available. Exit **2** denotes invalid input or a runtime failure; **130** denotes a handled interruption. `reference_validation` remains `not_assessed`: a study-specific reference comparison is required before claiming literature reproduction. A sum-rule diagnosis never modifies the released PDF set.

## Use the numerical core directly

`Moment` and `integrate_moment` accept a native `xf(pid,x,Q)` callback, actual x nodes, provider bounds and flavour list. This permits another scientific provider later without changing the integral definition. `grid_x_knots` reads standard `lhagrid1` subgrids; other formats need a provider for their real interpolation nodes.

`summarize_members(values, error_type, ...)` also operates on saved observables, independently of the integrator. The standalone functions use Python's standard library. Neither function substitutes for the host's choice of quantity, range, statistical definition or scientific interpretation.

## Verification and references

Analytic tests cover the xf weight, logarithmic Jacobian, noninteger moment orders, signed flavour combinations, range checks, cutoff partitioning, replica normalization and Hessian formulas. The small saved-member fixture is from the user-supplied photon study and tests **statistics**, not new interpolation or integration. Real-grid regression results and exact verification scope are recorded in [the validation note](pdf-moments-validation.md).

Technical sources: [NNPDF code and dependencies](https://nnpdf.mi.infn.it/nnpdf-open-source-code/), [NNPDF documentation](https://docs.nnpdf.science/), [LHAPDF Python example](https://www.lhapdf.org/_2examples_2pythonexample_8py-example.html), [PDFSet uncertainty API](https://www.lhapdf.org/classLHAPDF_1_1PDFSet.html), and the native LHAPDF 6.5.4 `PDFSet.cc`, `PDF.h` and Python binding used in verification. Case reference: [arXiv:1712.07053v3](https://arxiv.org/pdf/1712.07053v3), Table 3.1. The regression does not introduce a new fit.
