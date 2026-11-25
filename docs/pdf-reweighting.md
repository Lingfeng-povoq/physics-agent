# Replica reweighting with explicit likelihood

`physics_agent.tools.pdf_reweighting.ReplicaPosterior` is a one-step
weighted empirical posterior on a complete initially unweighted Monte Carlo
PDF ensemble. It consumes aligned total chi-squared values, not predictions
of a newly fitted PDF. Data binding, fixed covariance and FK prediction can
use [dataset comparison](dataset-comparison.md). Derive other observables
from the same verified ensemble using [member-resolved tools](pdf-derived.md).

## Choose the conditioning prescription

For fixed covariance C, the full Gaussian data-vector likelihood is
proportional to exp(-chi2/2). The NNPDF chi-shell prescription instead uses
chi2**((n_data-1)/2)*exp(-chi2/2), as in the pinned
[validphys implementation](https://github.com/NNPDF/nnpdf/blob/396290146b1de48363a41120cdd769d0d2f1fcde/validphys2/src/validphys/reweighting.py)
and the [NNPDF method paper](https://arxiv.org/abs/1108.1758).
These are distinct conditioning prescriptions. Require the explicit choice
`gaussian_vector` or `nnpdf_chi`; no universal default. Use the total
chi-squared and actual retained point count for the stated likelihood.
For correlated data, use the full joint quadratic form, not a sum of
marginal subgroup chi-squared values.

The caller must verify that the information is new relative to the prior,
justify the likelihood, check overlap/correlations and fix the covariance
(and any t0 reference). Do not automatically treat previously fitted data
as new. The numerical core cannot determine data participation.

## Python core

```python
from physics_agent.tools.pdf_derived import Ensemble, MemberValues
from physics_agent.tools.pdf_reweighting import ReplicaPosterior

# Synthetic example, not a real PDF or measurement.
e = Ensemble("synthetic:prior", 4, "replicas")
chi2 = MemberValues(e, {0: 5., 1: 2., 2: 6., 3: 10.})
post = ReplicaPosterior(chi2, n_data=4, likelihood="gaussian_vector")
observable = MemberValues(e, {0: .3, 1: .2, 2: .4, 3: .6})
print(post.summarize(observable))
print(post.quantiles(observable))
print(post.diagnostics())
record = post.as_dict()
```

Member 0 is retained as a prior reference but never receives a weight.
The complete original member axis and ensemble identity are required.
Apply the weights only to the same verified ensemble, including evaluation
settings in its identity. Do not bypass identity checking to apply weights
from native FK predictions to signed PDF evaluations. Evaluate compatible
observables with the same policy, or establish a separately audited mapping.

The output includes probability weights (sum one), relative log weights,
exact zero-likelihood versus floating-point underflow diagnostics, entropy
effective replica count exp(-sum p log p), Kish count 1/sum p**2, maximum
weight and its member IDs. For n_data=1 the two formulas agree, including
at chi2=0; for n_data>1 the chi-shell weight at zero is zero. A likelihood
without positive support fails.

Posterior statistics are weighted empirical population moments
(sum p O; sum p (O-mean)**2), not the standard error of an estimated mean.
Prior population spread and prior member 0 are separate. Quantiles are the
inverse weighted empirical CDF without interpolation; endpoints use the
positive-weight support. Covariance uses the same weighted member pairing.
Low effective sample size or an apparently tiny posterior error does not
prove a reliable constraint. Report prior support and weight concentration;
do not hide degeneracy by unweighting. Use a suitable predeclared diagnostic
for the particular scientific claim, not a universal acceptance threshold.

No sequential update of an already weighted prior, Hessian profiling,
new LHAPDF grid, alpha-rescaling study or fitting is implemented here.
The posterior is a weight vector attached to the original prior. Keep that
prior and all observable members available for reproducibility.

## Initial numerical checks

20 unit tests passed in the supervisor container using compatible previously
validated MemberValues/statistics source, including a dense deterministic
Gaussian-prior conjugate-posterior test. Replayed ten weight vectors (1000
replica weights) from saved W+jet, HERA and BCDMS 2.3 evidence arrays under
both prescriptions. Independent SciPy logsumexp/NumPy calculations agreed
to maximum absolute differences 1.12e-16 for weights, 9.10e-13 for
prediction means (in their native units), 3.56e-15 for population spreads
and 8.53e-14 for entropy effective count. This is a numerical replay only:
some of these data entered the priors, so it is not evidence of a valid
new-data posterior or a refit. Actual native validphys cross-check and a
scientifically justified new-data or explicitly synthetic-data study are
required on the local environment before release acceptance.
