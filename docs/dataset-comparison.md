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
fresh validphys run. The native integration has a separate real-data verifier below.

## Compare a registered NNPDF dataset

Use the local NNPDF 4.1.6 and LHAPDF scientific environment. Configure
`NNPDF_PROFILE_PATH` for the installed CommonData and prepared theory assets
and `LHAPDF_DATA_PATH` for the PDF grids before calling the tool. The native
loader also accepts an explicit `profile` path or mapping. The adapter resolves
the requested variant, theory and correction factors through the local loader.

```python
import json
from physics_agent.tools.nnpdf_comparison import prepare_nnpdf_dataset, compare_nnpdf_dataset

dataset = prepare_nnpdf_dataset(
    "HERA_NC_318GEV_EP-SIGMARED", theoryid=200, variant="legacy", unit="1",
    cuts="nocuts", select=lambda k: k["Q2"] >= 10,
    selection_label="Q2 >= 10 GeV^2",
)
k = dataset.kinematics
output = compare_nnpdf_dataset(
    dataset,
    ("NNPDF31_nnlo_as_0118", "NNPDF40_nnlo_as_01180"),
    groups={"low": k.index[k["Q2"] < 100], "high": k.index[k["Q2"] >= 100]},
    replica_ddof=0,
)
for pdf, result in output["comparisons"].items():
    print(pdf, result["groups"]["all"]["chi2_member0_per_point"])
with open("hera-comparison.json", "x") as stream:
    json.dump(output, stream, indent=2, allow_nan=False)
```

- Supply the unit shared by the registered data and its native theory
  prediction. For dimensionless observables use `"1"`. The provenance
  retains the declaration, registered observable units and plot label.
  Any unit conversion belongs to the registered native data and FK
  definitions.
- `cuts="internal"` applies the official theory-dependent filter rules.
  `"nocuts"` starts from the complete published CommonData. A `select`
  callable takes named middle kinematics indexed by original zero-based
  point ID. Return one boolean per point and record the selection with
  `selection_label`. The optional `point_ids` explicitly selects original
  points from those retained, and invalid IDs fail. `groups` reuses these
  original IDs to form separate marginal comparisons.
- The adapter validates the relation between the one-based CommonData and
  kinematics entries and the zero-based cuts, FK and prediction coordinates.
  It binds covariance axes to the labelled central, statistical and
  systematic arrays used by the native provider, and validates native
  prediction columns against the full loaded LHAPDF member axis.
- The default `covariance="experimental"` uses native experimental
  central values for multiplicative uncertainties. Pass `covariance="t0"`
  and an explicit `t0_pdf` to use its member-0 native prediction at the
  same theory, corrections and selection. The reference vector and its
  PDF fingerprints are saved. All compared PDFs use the same fixed
  covariance. The interface rejects registered systematics explicitly
  classified as theory-correlated or theory-uncorrelated when constructing
  an experimental-only covariance.
- The output holds the complete aligned data, predictions, member IDs,
  covariance, prediction summaries and member χ² values. Provenance
  includes the recorded point correspondence, actual CommonData, FK,
  correction and PDF file hashes, native settings, covariance prescription
  and cuts. Independent PDF sets receive separate results.
- `replica_ddof` controls standard deviations over replica members.
  Ordinary Hessian summaries use native metadata and an optional
  Hessian-only `confidence_level` in percent. For replicas the three χ² quantities
  are stored separately. The spread of member χ² describes sensitivity to
  the PDF members at fixed experimental covariance.
- For a justified one-step replica update, [the reweighting bridge](pdf-reweighting.md#python-core)
  binds the total member χ² and point count from one explicitly selected group.


### Verification

[The real-data verifier](../examples/check-dataset-comparison.py) runs the
frozen W+jet comparison, the complete frozen HERA selection and its two
marginal subgroups, and an explicit BCDMS subset with internal cuts and
fixed `t0`. It saves the point mapping, covariance and every prediction and
χ² in JSON and compressed arrays. The independent FK reader in the verifier
is limited to the frozen HERA DIS fixture. The production interface uses the
official native convolution for all datasets.

```bash
PYTHONPATH=src python examples/check-dataset-comparison.py \
  --theory-share /path/to/nnpdf --pdf-path /path/to/pdfsets \
  --wjet-workflow /path/to/passed/wjet-run --t3-reference /path/to/frozen/t3-results \
  --output runs/dataset-comparison-validation-v1
```
