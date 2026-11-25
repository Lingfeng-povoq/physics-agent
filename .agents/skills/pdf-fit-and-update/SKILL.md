---
name: pdf-fit-and-update
description: "Determine or update parton distributions from data: Bayesian replica reweighting, Hessian profiling, PDF refit and closure studies. Use only when the research question requires an actual posterior or fit; data-theory comparison alone is not an update."
---

# Determine or update PDFs

Identify the baseline, new data/theory/parametrization and desired inference:

- Reweight an adequate Monte Carlo prior with an explicit new-data likelihood.
- Profile eigenvector coordinates under a defined tolerance and justified local response.
- Refit when the intended change exceeds the chosen update approximation.

Check prior data participation, overlap and correlations. Do not count the same information twice. Select the relevant [inference method](../../../skills/references/inference-methods.md) and inspect the installed upstream workflow. The project does not yet have a scientifically validated general update/fit adapter; use a matching native method or develop the missing integration within authorization. Do not substitute a plot or chi-squared comparison.

Prepare actual data, theory and prior/evolution resources. For a fit, record basis, constraints, preprocessing, pseudodata, split, seeds, optimizer/stopping and selection. For an update, record likelihood, normalized weights or eigenvector coordinates and assumptions. Run a small meaningful diagnostic before production; preserve pilot/final distinction and failed replicas.

For reweighting, check weight concentration and the defined effective ensemble size; resampling cannot restore lost prior support. For profiling, check pulls and response validity. For a fit, check training/validation, constraints, accepted replicas, evolution and postselection. Use the native checkpoint mechanism only when it exists.

Deliver the actual updated representation and before/after observables, uncertainty and validation evidence. Distinguish in-sample improvement from independent prediction; make no claim of a completed fit/update until it has run.
