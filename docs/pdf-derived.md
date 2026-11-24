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

The core was tested on the frozen source snapshot at ef94079dafca12bbf6ebee46911b6c5758a22947: 29 new unit tests passed. Saved-array replay covered 2,020 T1 luminosity ratios, 1,010 T2 component totals, 808 pointwise and 808 integrated strange-sea ratios, 180 covariances and 90 correlations. Maximum absolute errors were zero for the ratios, 1.11e-16 for totals, 5.93e-21 for covariance and 8.88e-16 for correlation. These are algebra checks, not fresh LHAPDF/validphys calculations. Native grid evaluation and full repository regression remain required before scientific acceptance.
