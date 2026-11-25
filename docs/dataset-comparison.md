# Fixed-covariance dataset comparisons

`physics_agent.tools.dataset_comparison` is a numerical core, not a new PDF
convolution backend or covariance model. Use the official NNPDF/validphys
loader, FK prediction and covariance providers to construct inputs.

```python
from physics_agent.tools.dataset_comparison import (
    ExperimentalData, MemberPredictions, compare_dataset,
)
from physics_agent.tools.pdf_derived import Ensemble

# Synthetic example: real identities must come from verified provenance.
data = ExperimentalData(
    "dataset:release:selection", [10, 20], [1., 2.], [10, 20],
    [[4., 1.], [1., 2.]], "experimental covariance, data-centred",
)
ensemble = Ensemble("pdf:release", 3, "replicas")
pred = MemberPredictions(
    data.identity, ensemble, [10, 20], [0, 1, 2],
    [[2., 3., 1.], [4., 1., 5.]],
)
result = compare_dataset(data, pred, groups={"first": [10]}, replica_ddof=0)
print(result["groups"]["all"]["chi2_member0_per_point"])
```

## Contract

- Supply unique original point IDs and complete native member IDs, not row
  positions guessed from shapes. Both covariance axes must have the supplied
  covariance ID order; the adapter must verify that assertion. Inputs with
  different ID orders are explicitly aligned. Missing or duplicate IDs fail.
- Dataset identity must identify the data, variant and retained selection.
  Ensemble identity must identify real PDF inputs and evaluation conventions.
  The numerical core checks labels but does not certify the caller's provenance.
- Supply a fixed, finite, symmetric positive definite covariance with an
  explicit prescription label. Diagonal equilibration followed by Cholesky
  solves the quadratic form. Normalized asymmetry above 1e-12 fails;
  roundoff-level asymmetry is symmetrized for the solve and reported.
  No automatic regularization or pseudoinverse.
- All PDF members use the same supplied covariance. No PDF or theory
  covariance is automatically added. If the physical covariance depends on
  a t0 prediction, construct and record that fixed reference explicitly.
- Subgroup chi2 uses the principal covariance submatrix (marginal), not a
  submatrix of the precision matrix. It is not additive across correlated
  subsets. No conditional or nuisance-profile decomposition is implied.
- Prediction of member 0, chi2 of member 0, mean of replica chi2, and chi2
  at the replica-mean prediction are separately available. The default
  replica ddof=0 follows the existing W+jet workflow; set ddof explicitly
  for each study. Ordinary Hessian statistics use existing prescriptions.
  The spread of member chi2 values is not a chi-square sampling law or a
  goodness-of-fit p-value.
- The returned JSON-compatible dictionary contains all aligned inputs,
  prediction summaries and member chi2 values. Preserve the original native
  tables, data/theory/covariance provenance, cuts, kinematics and member
  mapping separately. Not a multi-dataset correlated likelihood or a fit.

## Initial checks

31 analytic and boundary tests passed in the supervisor container.
Saved-array replay of T3 HERA (317 points, 2 PDFs, 101 members each)
reproduced all 606 full/low/high member chi2 values, with maximum absolute
difference 2.2737367544323206e-13, including a deliberate permutation of
prediction rows and member columns. This replay used compatible ensemble
and statistics modules from the earlier frozen source snapshot, not a
fresh validphys run. The full current-branch tests and native scientific
adapter remain to be validated on WSL.
