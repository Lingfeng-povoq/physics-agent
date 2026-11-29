# Member-aligned PDF derived observables

The provider-independent core `physics_agent.tools.pdf_derived` operates on complete unweighted PDF ensembles. It reuses the existing replica and ordinary Hessian uncertainty prescriptions in `pdf_statistics.py`.

## Python interface

```python
from physics_agent.tools.pdf_derived import (
    Ensemble, MemberValues, linear_combination, ratio,
    replica_quantiles, replica_covariance, replica_correlation,
)

# Synthetic example; real identities and member counts come from verified input metadata.
e = Ensemble("synthetic:release-A", 4, "replicas")
s = MemberValues(e, {0: .2, 1: .18, 2: .2, 3: .22})
sbar = MemberValues(e, {0: .2, 1: .19, 2: .2, 3: .21})
light = MemberValues(e, {0: .5, 1: .44, 2: .5, 3: .56})
r = ratio(linear_combination([(1, s), (1, sbar)]), light,
          denominator_rtol=1e-3)
print(r.negative_denominator_members, r.near_zero_denominator_members)
if r.complete:
    print(r.as_observable().summary(replica_ddof=1))
    print(replica_quantiles(r.as_observable()))
```

- `Ensemble`: explicit identity, total size including member 0, error type, and native confidence level for Hessian ensembles.
- `MemberValues`: immutable complete mapping of actual integer member IDs to finite real values. The caller must reject duplicate source rows before constructing a mapping.
- `linear_combination`: aligned member algebra, with coefficients and units chosen by the caller.
- `ratio`: full member slots and denominator diagnostics; no clipping, exclusion or replacement.
- `summary`: existing native-representation statistical prescription, retaining member 0 separately.
- `replica_quantiles`, `replica_covariance`, `replica_correlation`: unweighted replica statistics, excluding member 0.

Pairing requires matching ensemble identities and error metadata. Matching member numbers of independent fits do not establish a joint distribution. Identity must be derived from actual set/release, member-grid mapping and fingerprints, and relevant evaluation settings, not the observable label. The core cannot verify a caller's identity assertion.

For ratios, compute each member quotient before summarizing. Zero denominators and nonfinite quotients retain their member IDs and a None result; complete summaries are refused. Signed finite values are retained. Near-zero diagnostics use the explicit threshold atol + rtol * max(abs(denominator members)); defaults flag only exact zeros. An unstable finite ratio can have formal statistics without a meaningful Gaussian interpretation.

Moments use the existing finite-range integration tool (see [pdf-moments.md](pdf-moments.md)). For a ratio of moments, integrate each operand separately, then divide aligned members. Do not integrate the pointwise ratio instead.

## Validation status

The core was tested on the frozen source snapshot at ef94079dafca12bbf6ebee46911b6c5758a22947: 29 new unit tests passed. Saved-array replay covered 2,020 T1 luminosity ratios, 1,010 T2 component totals, 808 pointwise and 808 integrated strange-sea ratios, 180 covariances and 90 correlations. Maximum absolute errors were zero for the ratios, 1.11e-16 for totals, 5.93e-21 for covariance and 8.88e-16 for correlation. Those checks replayed saved member arrays. The direct LHAPDF interface below has a separate real-grid verification script.

## Direct LHAPDF evaluation

Configure `LHAPDF_DATA_PATH` before the first LHAPDF call in the process. Point
it at local PDF directories containing set folders. The Python API loads the
complete set and does no downloading. Use a fresh process after changing the
search roots or replacing a named set because LHAPDF caches native metadata.
The direct interface checks the native member type at each ID. For the two
verified historical NNPDF postfit releases with a replica header on member 0,
the [PreHera / PreLHC study](../examples/prehera-prelhc/README.md) uses a
release-pinned local header copy and checks that the central evaluation is unchanged.

```python
import json

from physics_agent.tools.lhapdf_derived import LHAPDFEnsemble
from physics_agent.tools.pdf_derived import member_covariance, member_correlation, replica_quantiles
from physics_agent.tools.pdf_moments import Moment

pdf = LHAPDFEnsemble("NNPDF31_nnlo_as_0118", data_version=1, positivity="signed")
strange, light_sea = {3: 1, -3: 1}, {-2: 1, -1: 1}
xf = pdf.point(strange, x=0.02, Q_GeV=2, convention="xf")
f = pdf.point(strange, x=0.02, Q_GeV=2, convention="f")
point = pdf.point_ratio(strange, light_sea, x=0.02, Q_GeV=2, denominator_rtol=1e-8)
integrated = pdf.moment_ratio(
    Moment(strange, order=2, Q_GeV=2, x_min=1e-4, x_max=0.8),
    Moment(light_sea, order=2, Q_GeV=2, x_min=1e-4, x_max=0.8),
    denominator_rtol=1e-8,
    extreme_abs=10,
)
with open("integrated-ratio.json", "x") as output:
    json.dump(integrated.as_dict(), output, indent=2, allow_nan=False)

a, b = point.ratio.as_observable(), integrated.ratio.as_observable()
print(f.members.summary(), b.summary(replica_ddof=1), replica_quantiles(b))
print(member_covariance(a, b), member_correlation(a, b))
```

- Coefficients are finite numbers keyed by integer PDG IDs. Use 21 for
  the gluon. Every requested flavour must exist in every member.
- `positivity="signed"` sets LHAPDF's `ForcePositive` to zero before
  evaluation. `"native"` retains each member's native setting. Neither clamps
  a signed linear combination or a ratio after evaluation.
- Supply `0 < x <= 1` and Q in GeV. Each member's x and Q grid bounds apply.
  `extrapolation="error"` is the default. Explicit `"native"` enables the
  grid's extrapolator for x and records any external evaluations or moment
  contributions. Q must remain within each member's grid under either policy.
- `moment(Moment(...))` evaluates one integral. In `moment_ratio`, the two
  operands may have different PDG coefficients, orders, scales and x bounds.
  Each is integrated separately with the existing moment quadratures.
- Use `divide(a, b)` on evaluated observables with a matching ensemble identity.
  This also supports points at different x or Q when that ratio is intended.
  The identity binds the release, member mapping, SHA-256 hashes, LHAPDF
  version and effective settings. Observable coordinates are part of the
  definition and can differ across aligned operands.
- `as_dict()` retains all member IDs, raw operands, quotients, definitions,
  input metadata and file hashes. Moment records include alternate quadratures,
  per-segment error sums, cutoffs and external contributions. Set a
  study-appropriate tolerance when assessing convergence, especially for a
  small denominator. The estimates share the same LHAPDF interpolator.
- A zero denominator or nonfinite quotient yields JSON `null` at that member
  and prevents complete-ensemble statistics. Finite negative and extreme
  quotients remain in the results. The diagnostics list the largest absolute
  ratio and its member IDs. Optionally pass `extreme_abs` to flag every finite
  quotient with magnitude at or above that threshold.

### Statistics

`MemberValues.summary()` gives a replica mean and spread or the ordinary
Hessian prescription. It reports member 0 separately. Use
`replica_quantiles()` only for unweighted replicas. `member_covariance()`
and `member_correlation()` use paired replicas or Hessian displacements, as
appropriate. Replica covariance has configurable `replica_ddof`. Hessian
covariance uses displacements from member 0 for symmetric sets and ordered
half-differences for paired sets. Set `confidence_level` in percent for
Hessian covariance, which defaults to one sigma. Correlation is independent
of the Hessian CL and is undefined when either variance is zero.
Unsupported error prescriptions require their native method.

### Real-grid verification

Run [the validation script](../examples/check-pdf-derived.py) with an
environment containing the native LHAPDF binding, NumPy and SciPy. Supply
search roots with the local NNPDF3.1 NNLO, NNPDF4.0 NNLO and LUXqed17 grids.

```bash
PYTHONPATH=src python examples/check-pdf-derived.py \
  --pdf-path /path/to/pdfsets --output runs/pdf-derived-check-v1
```

The script sets numerical tolerances before evaluation and saves every
reference value and difference, integration diagnostics and statistical
comparisons. It uses direct LHAPDF values and QUADPACK adaptive Gauss–Kronrod
integration in linear x. The quadratures share the released grids, the
native interpolation and the partition knots.
