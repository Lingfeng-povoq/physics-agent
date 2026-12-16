---
name: pdf-statistical-analysis
description: "Analyze member-resolved PDF predictions: Monte Carlo and Hessian uncertainties, ratios, covariance/correlation, fixed-covariance chi-squared and sensitivity. Use when statistics or likelihood interpretation are needed, not to claim a fit without updating PDFs."
---

# Analyze PDF statistics

Fix the estimand, data/member axes, error representation, centre, interval and covariance/likelihood before summarizing.

| Available input | Use |
| --- | --- |
| Native PDF curves or distances | [validphys statistics and distance definitions](../../../docs/native-pdf-analysis.md#定义和替换参数). Preserve member 0, replica variance and the native denominator count. |
| Ordinary MC or Hessian representation conversion | [Native runcards and validation](../../../docs/pdf-representation.md). Check the paired versus symmetric member axis, CL, effective rank or finite sampling, and a downstream observable. |
| Replica PDF with one alpha_s pair | [replicas+as native route](../../../docs/pdf-alpha-s.md). Keep the appended centres outside ordinary replica statistics and record the one-sided envelope and quadrature rule. |
| Complete ordered member values | [pdf_statistics.summarize_members / MemberValues.summary](../../../docs/pdf-moments.md#statistical-conventions) |
| Aligned derived observables | [pdf_derived.ratio, member_covariance, member_correlation, replica_quantiles](../../../docs/pdf-derived.md#statistics) |
| Stored native prediction mean with all MC error columns | [PredictionBlock and score_block](../../../docs/dataset-comparison.md#stored-replica-predictions). Keep a missing member-0 convolution absent. Compare full and process-marginal statistics separately. |
| Data/prediction arrays with fixed covariance | [dataset_comparison.compare_dataset](../../../docs/dataset-comparison.md) |
| Registered dataset | [nnpdf_comparison.compare_nnpdf_dataset](../../../docs/dataset-comparison.md#compare-a-registered-nnpdf-dataset) |
| Several registered datasets sharing systematic sources or a fixed reference | [Joint comparison and covariance](../../../docs/dataset-comparison.md#compare-registered-datasets-jointly) |
| Noisy closure predictions | [`closure_diagnostics`](../../../docs/pdf-closure.md) with the declared reference covariance and measured point/member axes |

Preserve actual member IDs. Distinguish member 0, replica mean, variance normalization (ddof), and quantile intervals. Use the set's ordinary Hessian prescription and CL; weighted or compound error representations need a matching method. Replica quantiles are for unweighted replicas.

Propagate ratios and nonlinear observables member by member within a verified common ensemble. Equal numbers across independent fits do not establish correlations. Keep signed values and denominator diagnostics; undefined members preclude a complete summary. A long-tailed finite ratio need not have a useful Gaussian interpretation.

For [polarized DIS fits](../../../docs/pdf-polarized-fitting.md), use the polarized t0 prediction with its explicit boundary and preserve signed draws. Keep the fixed unshifted ratio denominator separate from the positivity tensor and compare chi-squared on the appropriate point masks.

For a [Future Test](../../../docs/pdf-future-tests.md), use the same experimental matrix for both fits. In validphys 4.1.6, the MC PDF contribution is the full sample covariance across the error replicas (`ddof=1`), with member 0 as the native score centre. Save the replica-mean score separately and keep finite-member diagnostics outside the primary ensemble.

For [inconsistent closure](../../../docs/pdf-inconsistent-closure.md), distinguish the generation, replica sampling, fitting and common evaluation matrices. Apply the scale to selected signed modes. Compute bias and closure variance from weight-based predictions in the same metric, and report the sample spread separately.

For [QED fits](../../../docs/pdf-qed-fitting.md), include the photon and all explicit evolved flavors in total momentum. Keep training-member and released-member identities explicit when computing spreads. The photon error from one iteration with additional errors disabled gives a conditional finite-member diagnostic.

For [external theory covariance](../../../docs/pdf-theory-covariance.md), keep the experimental and theory terms separate and check point axes, independence assumptions and the fitting/sampling routes. Compare identical residuals before interpreting changes in fitted predictions.

For a [converted publication table](../../../docs/commondata-ingestion.md), replay the experimental matrix from the original errors with the declared treatment and fixed reference. Signed percent modes become absolute source shifts. Preserve the published source identity when a named mode may correlate with another measurement.

Use the declared experimental source policy and common reference. Preserve named cross-dataset systematics using the joint native provider. For marginal subsets take principal covariance submatrices; their chi-squared values need not add to the full result. Distinguish member-0 chi-squared, mean replica chi-squared and chi-squared of the mean prediction. Report data count; PDF-member spread is not a goodness-of-fit sampling law.

Use [physics conventions](../../../docs/references/physics-conventions.md) for exceptional cases and the [native routes](../../../docs/references/execution.md) when the implemented contract does not cover the study. Save statistics and assumptions; assess fit participation before claiming predictive improvement. Correlation alone does not establish the effect of new data.
