# Native inconsistent closure with a controlled error model

Use a common PDF generating law, outer pseudodata draw and physical point axis.
Compare a consistent fit with a fit that rescales declared correlated error
amplitudes. Preserve the full signed source modes and their dataset identities.
[NNPDF inconsistent closure tutorial](https://docs.nnpdf.science/tutorials/inconsistent_closuretests.html)

For diagonal contributions \(D\) and signed coherent modes \(B\), the
generation covariance is \(D+BB^\mathsf{T}\). Scale entries of \(B\) at the
selected points and sources before forming the downstream covariance.
The associated within-dataset contribution scales as \(\lambda^2\).
A shared contribution across the boundary of a scaled dataset scales as
\(\lambda\). Other terms retain their original amplitudes. Handle named
systematics jointly across datasets where validphys identifies them as shared.

## Verified native example

The [example](../examples/inconsistent-closure) applies this contract to the
HERA inclusive neutral-current \(e^-p\) and \(e^+p\) reduced cross sections.
The base is the existing two-channel NLO training recipe with the cached
theory/FK and cuts. The common source is a released NNPDF4.0 NLO member 0.
The small paired experiment uses 20 fixed native training replicas per arm
with a common split within each pair, and the same stopping, optimizer
and postfit veto policy. The original recipe varies the split across replicas. Only
`MULT` systematics selected by `CORR` or `SPECIAL` in \(e^+p\) are scaled.
The exact parameters, weights, axes and tolerances belong to the case.
[Case contract](../examples/inconsistent-closure/study.json)

The native `vp-setupfit` filter creates the Level-1 draw using the covariance
at the generating law. The 4.1.6 filter imports its inconsistency class from
an absent module path in the tested installation. The example installs a
process-local alias to the actual upstream implementation. Neither its
generator nor its scaler is replaced. The independent preflight checks
the selected source columns and their names, absolute values in YAML, the
original point masks, native readback, and the actual matrix providers.
The equivalent \(\lambda=1\) check exercises the same branch. The filtered
YAML writes absolute MULT errors at the stored L1 values, from which the
reader recovers percentage shifts. The explicit common t0 reference at
the generating law then enters the fitting and Level-2 sampling matrices.
[Installed filter source upstream](https://github.com/NNPDF/nnpdf/blob/4.1.6/validphys2/src/validphys/filters.py)

The example uses `separate_multiplicative: false`, fixed common t0, and the
physical point basis. It captures fitting and sampling separately and records
the setup table separately. The independent verification uses source
columns and native readback on the same ordered axis. The noise draws use
the same group-level seed in each pair. The independent covariance and
pseudodata checks include the nonzero cross-dataset block.

## Execution

Use the existing scientific environment, finite worker limits, one numerical
thread and explicit NNPDF/LHAPDF paths. The evidence package replay instructions
cover the commands for allocating a new work directory, preparing all arms,
running the first planned replica as a smoke test, then using
[dispatch.py](../examples/inconsistent-closure/dispatch.py) to complete the
native n3fit, EKO and postfit steps. Successful native outputs and receipts
are reused at the stage boundary. The two primary cards are
[control](../examples/inconsistent-closure/control.yml) and
[underestimated](../examples/inconsistent-closure/underestimated.yml).
[identity.yml](../examples/inconsistent-closure/identity.yml) is a filter
check with unit scale.

[analyse.py](../examples/inconsistent-closure/analyse.py) restores the saved
networks and checks the original physical point predictions, native training
and validation submatrix losses, EKO nodes and LHAPDF member mapping. It
retains the earlier separate off-node readback convention. The authoritative
physics comparisons use the saved network predictions. A standalone
[verifier](../examples/inconsistent-closure/verify.py) replays the input
construction, pseudodata and Gaussian quadratic forms from the archived
inputs and arrays.

## Interpret one outer experiment

Use the common covariance \(C_{\rm gen}\) to compare both centres and both
member ensembles. [closure_diagnostics](pdf-closure.md#array-interface)
defines bias as a quadratic form and normalizes the closure variance with
\(R\). Use \(R-1\) for the sample spread. Retain the all-trained and native
postfit-selected summaries and disclose the vetoes. Score the same
generating-law and mean residuals using more than one matrix to see the
separate changes in centres and precision. This check addresses the
response conditional on one draw. Coverage needs multiple independent
outer experiments. [Pseudodata provider](https://github.com/NNPDF/nnpdf/blob/4.1.6/validphys2/src/validphys/pseudodata.py)
