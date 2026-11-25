---
name: pdf-statistical-analysis
description: "Analyzes uncertainties and statistical comparisons in parton-distribution research. Use for Monte Carlo or Hessian PDF errors, data-theory chi-squared, nuisance treatments, correlations, PDF sensitivity, ensemble comparisons, or uncertainty propagation through derived observables."
---

# Analyze PDF research statistically

## Specify the statistical question

Identify the estimand: uncertainty of a prediction, agreement with data, difference between PDF sets, sensitivity to a parton combination, or a fit diagnostic. Resolve the predicted/data arrays, point ordering and error representation. Read [physics conventions](../../../skills/references/physics-conventions.md), sections "Ensembles and propagated errors" and "Data, covariance and likelihood".

Write down the centre, interval/variance prescription, confidence level, likelihood and covariance components used. Use the task's definitions; no particular replica count, cuts policy or covariance composition is a universal default.

## Apply the appropriate method

- Monte Carlo ensembles: select actual error members and weights; distinguish ensemble mean, declared central member, standard deviation and quantile interval. Preserve the intended normalization of the variance.
- Hessian sets: use their eigenvector prescription, symmetry/asymmetry, tolerance and confidence-level conversion. Do not apply the replica standard deviation to eigenvector members.
- Derived quantities: propagate the ensemble or eigenvector variations through the quantity. Independent sets' matching member numbers do not establish a joint distribution.
- Data comparisons: align the data, predictions and full covariance; retain cross-dataset correlations when present. Define nuisance shifts, normalization constraints and any t0 prescription explicitly.
- Correlation/sensitivity studies: define the coefficient or response measure, its ensemble and kinematic domain. Correlation identifies sensitivity; it does not by itself establish the effect of adding data to a fit.

Choose a matching [execution route](../../../skills/references/execution.md). If a project adapter supports only one representation, use an appropriate native method or extend the adapter; keep the requested statistical question intact.

For complete ordered member observables, `physics_agent.tools.pdf_statistics.summarize_members` implements replica and ordinary Hessian prescriptions. Read [its conventions and limits](../../../docs/pdf-moments.md#statistical-conventions) before use; this does not add Hessian support to every existing backend.

For [native derived quantities](../../../docs/pdf-derived.md#statistics), use the complete aligned `MemberValues` for summaries and `member_covariance` or `member_correlation` for paired results. Use `replica_quantiles` only for unweighted replicas. Inspect zero, near-zero, negative and extreme-ratio diagnostics before reporting a spread. Undefined members prevent a complete ensemble summary.

For [fixed-covariance comparisons](../../../docs/dataset-comparison.md), keep the experimental or explicit fixed-t0 prescription unchanged across all compared PDFs. Report member-0 χ², mean of replica χ² and χ² of the replica-mean prediction individually. Subgroups use principal covariance submatrices in original point coordinates.

## Check and interpret

Use a stable linear solve for covariance quadratic forms. Resolve singular modes through the specified statistical model, not by an undocumented regularization. Inspect influential bins and nuisance shifts where they help explain a discrepancy.

Separate central statistics from their distribution across members. State the retained data count; chi-squared per point is not automatically a reduced chi-squared with fitted degrees of freedom. Convert differences into significance only under an applicable sampling model.

Check whether comparison data participated in each fit before claiming predictive performance. A narrower band or a smaller chi-squared on one dataset is insufficient to rank global PDF quality.

## Deliver

Save statistics, propagated uncertainties, method settings and the input/output correspondence. Supply the quantitative answer and its assumptions to pdf-report-results, with relevant checks through pdf-validate-results. A request to determine a new PDF ensemble belongs to pdf-fit-and-update.
