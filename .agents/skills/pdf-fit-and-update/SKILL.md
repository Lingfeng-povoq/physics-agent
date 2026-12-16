---
name: pdf-fit-and-update
description: "Determine or update parton distributions from data: Bayesian replica reweighting, Hessian profiling, PDF refit and closure studies. Use only when the research question requires an actual posterior or fit; data-theory comparison alone is not an update."
---

# Determine or update PDFs

Identify the baseline, new data/theory/parametrization and desired inference:

- Reweight an adequate Monte Carlo prior with an explicit new-data likelihood.
- Profile eigenvector coordinates under a defined tolerance and justified local response.
- Refit when the intended change exceeds the chosen update approximation.

Check prior data participation, overlap and correlations. Do not count the same information twice. Select the relevant [inference method](../../../docs/references/inference-methods.md) and inspect the installed upstream workflow. For a complete unweighted MC prior with fixed-covariance total member χ², use [`ReplicaPosterior.from_dataset_comparison`](../../../docs/pdf-reweighting.md#python-core) and choose `gaussian_vector` or `nnpdf_chi` explicitly. The installed validphys comparison and the synthetic-data update verify this one-step path. For a supported linear Hessian update, see [`profile_dataset`](../../../docs/pdf-profiling.md). Declare the native member steps and prior precision explicitly. For refits or unsupported update models, select a matching native method within authorization.

For an unpolarized, single-experiment real-data fit with standard t0 sampling, use the [fit-study controller](../../../docs/fit-study.md). Check the card digest, candidate pool, vetoes and resource limits before the pilot. Use `fit resume` for technical recovery. Recompute the native veto over the full enlarged pool after scientific exclusions. Inspect off-node diagnostics and integration warnings separately from convergence and postfit.

Prepare actual data, theory and prior/evolution resources. For [fixed-boundary QCD evolution](../../../docs/pdf-evolution.md), use native EKO cards with explicit (Q, nf), matching and member identity. For a native fit or [closure](../../../docs/pdf-closure.md), use [`NativeFit`](../../../docs/pdf-fitting.md) and retain the native preparation, training, evolution and postfit records. Record basis, constraints, preprocessing, pseudodata, split, seeds, optimizer/stopping and selection. For an update, record likelihood, normalized weights or eigenvector coordinates and assumptions. Run a small meaningful diagnostic before production; preserve pilot/final distinction and failed replicas.

For a [polarized fit](../../../docs/pdf-polarized-fitting.md), use the native polarized basis, TSR and signed data. Recover the original member seed with saved weights and register the fixed unpolarized boundary before prediction.

For reweighting, check weight concentration and the defined effective ensemble size; resampling cannot restore lost prior support. For profiling, check pulls and response validity. For a fit, check training/validation, constraints, accepted replicas, evolution and postselection. Use the native checkpoint mechanism only when it exists.

For a [controlled inconsistent closure](../../../docs/pdf-inconsistent-closure.md), validate native filtering and the actual training and sampling routes before the paired batch. Preserve original replica IDs, stop records and vetoes.

For a [native QED fit](../../../docs/pdf-qed-fitting.md), pass the verified photon into n3fit and saved-weight recovery. Check photon-aware momentum normalization and preserve the chain from postfit member through training member to the LUX source and cache.

For [native fit iteration](../../../docs/pdf-fit-iteration.md), preserve both cards and original member identities, check the changed t0, preprocessing and seeds, and compare on the same experimental data and one fixed covariance.

For [native hyperopt and R_O](../../../docs/pdf-hyperopt.md), keep dataset folds and early-stopping masks explicit, verify the native ranking terms and postfit-to-training replica mapping, and replay the validation diagonal before interpreting the cross scores.

With [a theory covariance](../../../docs/pdf-theory-covariance.md), declare the fitting and sampling switches, protect the centre prescription and data axis, and compare on fixed evaluation matrices. Verify the actual draws and avoid reusing the same error in both inputs.

Deliver the actual updated representation and before/after observables, uncertainty and validation evidence. Distinguish in-sample improvement from independent prediction; make no claim of a completed fit/update until it has run.
