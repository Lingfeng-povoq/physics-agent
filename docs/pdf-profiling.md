# Fixed-covariance Hessian profiling

`physics_agent.tools.pdf_profiling.profile_dataset` fits a linear Hessian
response to selected data with a fixed experimental covariance and a
declared positive-definite quadratic prior precision. The parameter posterior
propagates through the response of other observables on the same published
member basis.

## Coordinates, experimental likelihood and prior

A `HessianBasis` binds the verified `Ensemble`, one positive native member
distance per direction, and a coordinate label. Symmetric Hessian directions
use members 1…N in order. Paired directions use ordered members (1,2),
(3,4), etc. The first member in each pair defines the positive orientation of
the corresponding coordinate. Member 0 supplies all prior central predictions.
Using the native member distance *s*, the linear response is `(plus-minus)/(2*s)`
for a pair and `(shifted-central)/s` for a symmetric direction.

`HessianBasis.gaussian_sigma(ensemble)` converts a published two-sided
Gaussian confidence level into a native step in one-sigma coordinates.
The coordinate label and confidence level are stored separately from the
prior penalty matrix. The original fit's tolerance is a separate method
input. To use coordinates supplied by an analysis, construct the basis
with its explicit `native_steps` and record the interpretation. For a unit
Gaussian in the chosen coordinates use `penalty=np.eye(n_directions)`.
For another declared quadratic precision, pass the SPD matrix and its method
label. The optional `penalty_direction_ids` binds arbitrary order on both
axes to the canonical direction IDs.

With data *d*, central prediction *t₀*, response *J*, experimental
covariance *C*, and precision *P*, the objective is

```text
chi_data(z) = (d - t0 - J z)^T C^-1 (d - t0 - J z)
objective(z) = chi_data(z) + z^T P z
prior parameter covariance = P^-1
posterior parameter covariance = (P + J^T C^-1 J)^-1
```

The implementation whitens the data likelihood and solves the augmented
system by QR. It forms covariance matrices through triangular solves.
It returns the optimum in declared coordinates, prior and profiled data
χ², prior penalty, total objective, covariance, point and member mappings,
and diagnostics. All data and prediction axes come from the
[fixed-covariance dataset interface](dataset-comparison.md).
The method assumes a fixed covariance and quadratic prior. Dynamic or
asymmetric tolerance needs a supported extension and an independent
validation case. [Paukkunen–Zurita](https://arxiv.org/abs/1402.6623) · [Schmidt–Pumplin–Yuan](https://arxiv.org/abs/1806.07950)

## Call and propagate

```python
import numpy as np

from physics_agent.tools.dataset_comparison import ExperimentalData, MemberPredictions
from physics_agent.tools.pdf_derived import Ensemble
from physics_agent.tools.pdf_profiling import HessianBasis, profile_dataset

# r is the selected Hessian PDF entry returned by compare_nnpdf_dataset.
e = Ensemble(**r["ensemble"])
basis = HessianBasis.gaussian_sigma(e)
data = ExperimentalData(r["dataset_identity"], r["point_ids"], r["data"],
                        r["point_ids"], r["covariance"], r["covariance_label"])
pred = MemberPredictions(data.identity, e, r["point_ids"], r["member_ids"],
                         r["predictions"])
fit = profile_dataset(data, pred, basis, penalty=np.eye(len(basis.direction_ids)),
                      penalty_label="unit Gaussian in the declared coordinates")
record = fit.as_dict()
# observable is a MemberValues from the same PDF, settings and original member axis.
prediction = fit.propagate({"reported observable": observable})
```

Build the scientific question and check prior data participation before choosing
the likelihood. For equally bound PDF observables, supply the actual flavour
sum, ratio, moment or luminosity members. The propagated center is the
observable's member-0 value plus its linear response applied to the parameter
shift. Its posterior variance is the propagation of the parameter posterior
covariance. A propagated ratio or luminosity and re-evaluation on linearly
shifted PDF constituents are distinct calculations. The verifier saves both
for the ratio and luminosity, and checks the W+jet response by reconvolving
the linearly shifted PDFs with the native hadronic FK contraction.

The diagnostic lists directions with a displacement beyond the declared
fraction of a published native step. For paired members the even term
`(plus+minus)/2-central` measures their diagonal quadratic departure at that
step. After step scaling it is reported as an estimate along the profile and
never changes the fitted objective. Off-diagonal curvature and general
nonlinear response require additional evaluations. Symmetric members supply
a single shift per direction and therefore offer no paired even diagnostic.

## Validated scope

The real check uses 101 members of `NNPDF31_nnlo_as_0118_hessian` with
native positivity, 16 W+jet bins, legacy FK, theory 200 and QCD corrections.
LHAPDF, validphys and the registered adapter were actually evaluated.
This public set is a [Monte Carlo to Hessian conversion](https://arxiv.org/abs/1505.06736).
The set info omits ErrorConfLevel. LHAPDF 6.5.6 resolves it to 68.268949…%,
while validphys 4.1.6 uses 68.0%. Compare their prior uncertainties after
converting to the same Gaussian coordinates, keeping the two original
conventions in the record. [NNPDF conversion guide](https://docs.nnpdf.science/tutorials/mc2hessian.html)

The preregistered synthetic update uses fixed experimental covariance,
a known displacement and a PCG64 noise seed. The solution was cross-checked
by an independent precision-matrix calculation and an independent SciPy
optimizer. Analytic tests cover paired responses and general SPD precision.
Real profiling evidence covers the released symmetric Hessian representation
and a unit Gaussian prior. Full nonlinear profiling and a new grid are
outside this interface.

```bash
PYTHONPATH=src python examples/check-pdf-profiling.py \
  --config examples/pdf-profiling-validation.json \
  --profile /path/to/prepared/nnprofile.yaml \
  --pdf-path /path/to/pdfsets --output runs/profile-252-validation-v1
```

Use a local profile with the matching registered dataset and prepared theory
assets. The verifier saves the full input matrix, noise, response, parameter
shift, posterior covariance, prior errors and independent calculations.
