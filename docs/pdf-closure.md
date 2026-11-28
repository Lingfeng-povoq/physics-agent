# Noisy native closure and prediction diagnostics

Use [`NativeFit`](pdf-fitting.md) for preparation, sequential native n3fit
training, EKO export and postfit. The [HERA example](../examples/closure-hera)
keeps the same data selection, architecture, constraints and fixed split
as the Level-0 example. The Level-1 run trains two random initializations
on one noisy central vector. The Level-2 run trains 30 replicas on
independent MC draws conditional on that same central vector. The case
keeps every native veto pass. Its requested statistical sample has at
least 20 accepted replicas.

For a paired analysis of misestimated experimental uncertainties, use the
[controlled inconsistent closure example](pdf-inconsistent-closure.md).

## Pseudodata and covariance

The case reads actual NNPDF 4.1.6 providers. For vectors of full data,
`tstar` is the underlying-law prediction, `d1` is Level-1 data and
`d2[k]` is the MC pseudodata used by replica `k` in Level-2.

- Level-1 `d1 - tstar` is sampled with the experimental covariance
  built on law-valued CommonData. Native preparation uses the filterseed
  directly and builds this matrix without dataset weights.
- Level-2 `d2[k] - d1` is sampled with the covariance returned by the
  native sampling provider. The case has `use_t0_sampling: true`, so
  multiplicative errors use the t₀ predictions from the same generating
  member. The native effective seed includes the legacy dataset-name salt.
- Training uses the native experimental t₀ fitting covariance. The
  analysis measures residuals with that same fixed matrix and uses the
  principal submatrix for each split.

The setup and training covariances and the two sampling matrices are
saved independently. In the HERA case they agree to roundoff. In
general, equality depends on dataset weights, the choice of t₀ reference,
the handling of multiplicative systematics and any additional theory
covariance. This case has `separate_multiplicative: false`, with the
multiplicative covariance included in the correlated additive draw.
In NNPDF 4.1.6, the Level-1 generation path calls the positivity-mask
provider with its default disabled. Level-2 explicitly disables
`resample_negative_pseudodata`. These flags concern pseudodata.
The network's positivity constraints remain those in the original fit.

Inspect the native filtered data, then freeze all predicted pseudo-data
and split axes before training with [prepare-noisy-closure.py](../examples/prepare-noisy-closure.py).
After training, [analyse-noisy-closure.py](../examples/analyse-noisy-closure.py)
matches native saved targets and split files to the prepared arrays, reloads
each trained set of weights, and checks its prediction and EKO/LHAPDF
readback. n3fit's `erf_tr` and `erf_vl` compare against the member's own
pseudodata. Its full `chi2` compares with the common filtered Level-1
data. Saved scores retain both definitions on every split. The full
covariance carries correlations across the splits.

## Array interface

```python
from physics_agent.tools.pdf_closure import closure_diagnostics

result = closure_diagnostics(
    selected_predictions, tstar, d1, fixed_covariance,
    point_ids=measurement_ids,
    member_ids=original_selected_replica_ids,
    covariance_ids=covariance_axis,
    covariance_label="fixed experimental t0",
)
```

Pass all values in the identified measurement order and predictions shaped
`(replicas, points)`. Include only error members. Covariance labels identify
both axes and are explicitly aligned. The reference covariance must be
positive definite. Define $Q(a,b)=(a-b)^T C_{\mathrm{ref}}^{-1}(a-b)$ and
let $m$ be the arithmetic mean of the $R$ member predictions $p_k$.
The metrics are

| Quantity | Definition |
| --- | --- |
| Bias per point | $Q(m,t_\star)/N$ |
| Closure variance per point | (sum_k Q(p_k,m)/(RN)) |
| Level-1 $\Delta\chi^2$ per point | $[Q(m,d_1)-Q(t_\star,d_1)]/N$ |
| Prediction covariance and sample SD | (sum_k(p_k-m)(p_k-m)^T/(R-1)) and the square root of its diagonal |
| Prediction correlation | Prediction covariance divided by the outer product of sample SDs. A constant column has undefined correlation |

The prediction covariance may be rank deficient and is only a summary of
predictions. The fixed experimental covariance defines the metric. The
native n3fit and validphys checks use closure and covariance providers.
The reported Delta uses the per-point convention of the native
`delta_chi2_table`. The upstream relative bootstrap Delta has another
normalization. The persisted report also checks member 0 from LHAPDF
against the arithmetic mean of the exported error members.

The example saves marginal histograms, pointwise empirical percentiles,
correlation, and member-resampling intervals for bias, variance and Delta.
These intervals describe finite-member variation conditional on the same
pseudodata experiment and split. Testing coverage or typical bias
requires repeating independent Level-1 experiments and taking the
resulting distribution. The case's pointwise truth-in-interval fraction
is descriptive, and the measurement points are correlated.

The offline [NumPy verifier](../examples/verify-noisy-closure.py) reconstructs
the sampling draws from seeds, then independently evaluates the saved
per-member and ensemble results with symmetric eigendecomposition.
