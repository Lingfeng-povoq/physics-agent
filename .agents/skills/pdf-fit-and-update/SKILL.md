---
name: pdf-fit-and-update
description: "Determines or updates parton distributions from data. Use for a PDF refit, a dataset inclusion or removal study, Bayesian replica reweighting, Hessian profiling, closure studies or changes to fitting assumptions. Selects the method and connects to an actual fitting/update implementation."
---

# Determine or update PDFs

## Select the inference method

Resolve the requested change in data, theory or parametrization and the baseline/prior. Distinguish a new fit from a posterior update within an existing representation. A data-theory comparison alone does not update PDFs.

Read [inference methods](../../../skills/references/inference-methods.md) for the selected branch and [execution routes](../../../skills/references/execution.md) for actual tool availability. An absent project wrapper is a reason to bind a native implementation or develop an adapter, not to replace the study by a released-PDF plot.

- Refit when the question requires changing fitted data or assumptions beyond the chosen update approximation.
- Reweight an adequate Monte Carlo prior with an explicitly defined likelihood for new information.
- Profile Hessian coordinates only with a specified objective, tolerance and justified response approximation.

Check which data already entered the prior. Account for overlap and correlations; do not count the same information twice. If the choice of method changes the intended scientific claim, resolve that choice before production.

## Prepare and execute

Use pdf-prepare-inputs for data, theory, prior and evolution resources. For a fit, record parametrization/basis, constraints, preprocessing, train/validation prescription, seeds, hyperparameters, stopping and postselection. For an update, record its likelihood, weights or nuisance coordinates and the approximation being made.

Inspect the installed upstream workflow and prepare its native runcard or callable interface. Run a small diagnostic execution for a new integration, then perform the requested calculation with its declared resource and precision requirements. Keep pilot and final outputs distinguishable.

Track replica/job identities, failed fits or updates, actual software settings, and the source of reusable work. Use a supported native checkpoint or stage recovery when needed; do not infer training resumability from a saved result file.

## Assess the determination

For fits, inspect training/validation behaviour, convergence, selected/rejected replicas and the constraints actually imposed. Evolve and postprocess the result before treating it as a released PDF set. Use closure, stability or held-out checks where required by the claim.

For reweighting, inspect weight concentration and the effective ensemble size under the declared definition. Unweighting does not restore information lost through a collapsed prior. For profiling, check pulls and the adequacy of the local response approximation.

Compute the requested before/after PDFs and observables using pdf-compute-predictions and pdf-statistical-analysis. Preserve the distinction between in-sample improvement and independent predictive checks.

## Deliver

Return the fitted/updated representation, reproducible inputs, diagnostics and comparison evidence. State the method and the scope it supports. Use pdf-validate-results and pdf-report-results to complete the study; do not claim a fit or update succeeded before the corresponding calculation and checks have run.
