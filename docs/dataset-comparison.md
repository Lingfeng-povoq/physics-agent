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
  mapping separately. The joint adapter below uses this same fixed-matrix core.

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

For a user-provided release table with a compatible FK, first follow the
[publication ingestion and local CommonData route](commondata-ingestion.md).
The resulting overlay uses the same single-dataset comparison API with an
explicit profile.

## Compare registered datasets jointly

Use [the study example](../examples/joint-dataset-comparison.md) from the
`pdf-research-integration-v1` worktree. The public Python entry point is
`physics_agent.tools.nnpdf_joint_comparison.compare_nnpdf_datasets`.
It calls validphys 4.1.6 for registered CommonData, cuts and FK
convolutions, then evaluates all of the PDFs against one experimental matrix.

### Inputs

- Pass one or more `RegisteredDataset` descriptions with the registered
  dataset name, explicit variant (or `None` for the registered default),
  unit, cut policy, error policy, optional correction factors and one common
  `theoryid`. The adapter accepts unit dataset weight, native
  `"internal"` cuts or `"nocuts"`. An explicit list of original zero-based
  `point_ids` further restricts the chosen cuts. The order of datasets
  and explicit points determines the result axes. The supplied unit is a
  declaration of the common native data and theory unit for that dataset.
- `ExperimentalErrorPolicy` supplies a rationale and explicitly identifies
  retained named experimental types using `named_types`. Built-in
  `CORR` and `UNCORR` use their native dataset-local semantics. A shared
  experimental type with the same label contributes a joint signed
  systematic vector. Named types must be classified or explicitly excluded.
  For each exclusion, give the `ErrorExclusion(type_label, reason, prefix=False)`
  matcher and reason. Known `THEORY*` types require exclusion or another
  variant. Review the published definitions before classifying custom types.
  Conflicting rules, unmatched names or exclusions, and duplicate named
  columns within a dataset fail. Natively skipped sources and the specific
  policy decisions are recorded. The raw CommonData and its files are preserved.
- Choose `covariance="experimental"` for data-centred multiplicative
  errors or `covariance="t0"` with `FixedT0(pdf, member)`. Member 0 follows
  native `dataset_t0_predictions` with labelled central predictions checked
  for correspondence. Another valid member uses its native labelled FK
  prediction as the fixed reference vector. The reference can belong to a
  third PDF set. For either mode, validphys builds the joint experimental
  covariance once through `dataset_inputs_covmat_from_systematics` or
  `dataset_inputs_t0_covmat_from_systematics`. All compared PDFs and
  members use this matrix. Its SHA-256 over little-endian row-major float64
  bytes is referenced by each PDF result.
- Use distinct PDF set names. Each entry carries its own complete native
  member axis, release fingerprint, error type and uncertainty convention.
  Set `replica_ddof` explicitly when required by the study. The optional
  `confidence_level` applies to ordinary Hessian summaries. In a replica set,
  member 0, the replica mean prediction, the mean of replica χ² and the
  χ² of the replica mean are separately reported.

### Points, scores and saved data

Each point key is a JSON-encoded triple of canonical dataset name, resolved
variant and original zero-based ID. Original point 0 may appear in several
different dataset identities. Each dataset and variant pair must appear
once. The `point_mapping`, dataset cuts, native FK rows and per-PDF
prediction axes record the conversion from one-based CommonData coordinates
to the joint order. Missing or duplicate labels fail. The covariance axes
use this same point order. A matrix element has the product of its two point
units, so mixed-unit studies retain units for each axis position.

The `all` group reports the joint χ². Every dataset provides a marginal
group under its optional `label`, or its canonical dataset name by default.
For additional marginal groups, supply a mapping from names to sequences of
`JointPoint(dataset, resolved_variant, point_id)`. Use unique group names
and point identities present in the selected data. Each marginal calculation
uses the appropriate covariance principal submatrix. Correlated marginal
scores generally differ in sum from the full score. Each group records the
point count, the member scores and the member-0 χ² per point. The scaled
Cholesky check rejects non-positive-definite inputs.

The result is JSON-compatible and includes one common matrix, its axes and
reference vector, shared-source vectors, input provenance and one comparison
per PDF. Each prediction array is point-major with native member IDs as
columns. The [study runner](../examples/run-joint-dataset-comparison.py)
saves this result and the effective configuration. It uses a new output
directory and checks that the Python import resolves to the selected worktree.

### Supported representations and evidence

The joint adapter covers simple native one-file legacy and PineAPPL FK
operands. Compound FK and additional covariance models fall outside this
entry point. For a fixed matrix already built elsewhere, the labelled
array core above can evaluate the comparisons. The joint real-data checks
cover simple PineAPPL DIS with a shared fixed t0 and both replica and
symmetric Hessian grids. The data-centred joint provider and a singleton
reduction have analytic native-provider checks. The older single-dataset
legacy W+jet path has its own real regression. The single-dataset adapter
also has real paired Hessian evidence for the MSHT20 SLAC proton DIS FK,
including member-resolved predictions and both Hessian error conventions.
See [PDF representation validation](pdf-representation.md#实际验收入口).
The raw-error reconstruction and independent χ² arithmetic
use the native convolution arrays. See [the upstream tutorial](https://docs.nnpdf.science/tutorials/datthcomp.html)
and [validphys covariance providers](https://docs.nnpdf.science/_modules/validphys/covmats.html).

## Stored replica predictions

For an unweighted MC ensemble with all error-member predictions and a stored
mean prediction, use `physics_agent.tools.replica_replay`. This route also
accepts a genuine member-0 convolution in a separate field. The original
`MemberPredictions` interface still requires all members including 0.

```python
from physics_agent.tools.dataset_comparison import ExperimentalData
from physics_agent.tools.pdf_derived import Ensemble
from physics_agent.tools.replica_replay import (
    PredictionBlock, score_block, combine_independent_blocks,
)

points = ("a/4", "b/7")
data = ExperimentalData("A", points, [1, 2], points, [[1, .5], [.5, 1]], "experimental")
block = PredictionBlock("A", Ensemble("release", 3, "replicas"), points, (1, 2),
                        [[1, 3], [2, 4]], native_mean=[2, 3])
receipt = block.column_hashes()  # Persist at generation time.
score = score_block(data, block, {"a/4": "jet", "b/7": "W"})
result = combine_independent_blocks([score])
print(result["per_point"], result["process_weighted"], result["member0_per_point"])
# 2/3 (up to rounding), 1.0, None
```

Use stable release and selection identifiers, a common ordered axis and an
exhaustive mapping from every original point to one process. The replica
axis must be exactly 1 through N in publication order. The supplied mean must
agree with the predictions within reduction precision. Keep its original
dtype on input. Stored values and the mean recomputed in float64 are scored
separately. `member0=None` indicates missing data.

`score_block` whitens all columns with the shared scaled Cholesky kernel,
cross-checks the stored centre by a direct solve, and compares principal
submatrix results against a solve with cross-process covariance set to zero.
Combine only disjoint, independent experimental blocks in a common prescription
and verified ensemble. The caller establishes independence and original labels.
This algorithm does not infer missing shared sources or repair a covariance.

When loading a later copy, call `block.verify_columns(trusted_receipt)`.
The receipt uses canonical little-endian float64 column values and binds the
ordered points, ensemble, block and member label. Preserve input file hashes,
original precision, upstream grid identity and computation version separately.
Fingerprints derived from the same copy under review do not establish its
original provenance. See the [global fit checks](references/global-fit-checks.md)
and [two-archive example](../examples/nn40-local50/).
