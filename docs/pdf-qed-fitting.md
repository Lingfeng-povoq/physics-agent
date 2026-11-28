# Native QED fitting with a scoped LUX iteration

Use the native [QED fit tutorial](https://docs.nnpdf.science/tutorials/run-qed-fit.html)
and [the 4.1.6 runcard](https://github.com/NNPDF/nnpdf/blob/4.1.6/n3fit/runcards/examples/Basic_runcard_qed.yml)
as starting points. Match the published theory archive, the installed card,
the corresponding DIS FK resources and both EKO operators. The 40000100
distribution can use the historical 702 directory layout. Its actual files
and card determine the interpretation.

## Verified inputs

The [worked example](../examples/qed-fitting) takes four prescribed NNLO
source error members. The LUX PDF supplies the quark and gluon sources and
the structure functions. The t0 PDF supplies the central prediction for
multiplicative fit and sampling errors. The members and both roles are
declared in [study.json](../examples/qed-fitting/study.json). The
FiatLux version and the input artifacts belong to the evidence manifest.

Call the native configuration parser and
[Photon](https://github.com/NNPDF/nnpdf/blob/4.1.6/validphys2/src/validphys/photon/compute.py)
with the selected member list instead of enabling the setup action that
iterates over all error members. Use one call at a time. The example
[photon entry point](../examples/qed-fitting/photon.py) records the effective
FiatLux runcard, F2 and FL inputs, the source mapping and native cache bytes.
It checks a finer integral on predeclared x points using the same library.
This is an integration precision check within one implementation.
After generating the scoped cache, keep `compute_in_setupfit` false.
The fit launcher verifies filenames and hashes independently of the cache
directory naming convention. An iteration with additional LUX errors
disabled measures a conditional response to the selected inputs.

## Scale and density conventions

| Interface | Numerical quantity |
| --- | --- |
| FiatLux `EvaluatePhoton` at \(Q_{\rm in}^2\) | \(x\gamma(x,Q_{\rm in})\) |
| Native `replica_<id>.npz` | \(\gamma(x,Q_{\rm in})\), the density |
| Backward EKO | Densities on the full flavor/x basis |
| Network input and LHAPDF `xfxQ(22,x,Q)` | \(x\gamma(x,Q)\) |

The backward evolution contracts every input flavor on the EKO grid,
using the FiatLux density in the photon slot and the same public source
member for quarks and gluons. Take the resulting photon row. The native
model imposes the momentum sum rule with the resulting photon moment
included. The saved weight alone lacks this fixed photon input. Restore
the identical cache and configuration in a photon-aware network for
physical prediction. [Native normalization](https://github.com/NNPDF/nnpdf/blob/4.1.6/n3fit/src/n3fit/layers/msr_normalization.py)

A separate native EKO operator evolves the fitted flavor vector from Q0
to the published grid. Check its perturbative orders, node coordinates,
input/output bases and actual support. Native FK weights at Q0 may be
sensitive to the photon slot after evolution. Such weights by themselves
do not decompose the hard subprocess and evolution contributions.

## Run and validate

Use a dedicated validphys profile and isolated LHAPDF search paths. The
evidence package specifies the arguments for `photon.py`, the
[`NativeFit`-backed stage launcher](../examples/qed-fitting/fit.py),
[`analyse.py`](../examples/qed-fitting/analyse.py) and
[`publication.py`](../examples/qed-fitting/publication.py). Keep one
numerical worker, `maxcores: 1`, and fixed thread and process limits.
Experimental covariance, the generated replica data and train/validation
axes are checked against the native inputs. The resolved QED member is
captured at the model boundary and verified again after weight recovery.

Report the native momentum constraint and continuous signed moments as
distinct quantities. The [moment tool](pdf-moments.md) resolves the
finite grid range, quadrature convergence, internal cutoffs and a
declared finite continuation probe. Retain values outside an acceptance
gate and any negative estimates. Recompute the validation losses on
their declared physical support. Report EKO-node and off-node differences
separately. The complete postfit mapping identifies member 0, the error
members and their original LUX resources. One small fit and one iteration
give an implementation and conditional numerical test.
