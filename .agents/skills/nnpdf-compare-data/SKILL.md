---
name: nnpdf-compare-data
description: "Compares experimental collider data with predictions from released parton distribution functions using physics-agent and NNPDF/validphys. Use for data-theory plots, PDF dependence of cross sections, experimental-covariance chi-squared, or the ATLAS W+jet multi-PDF comparison. The named frozen nnpdf-wplus-jet-v1 benchmark uses nnpdf-reproduce-benchmark."
---

# Compare data with PDF predictions

## Define the scientific inputs

1. Identify the observable, units, dataset and variant, bin selection, PDF sets, theory ID, correction factors, scale settings and covariance prescription. Resolve these from the user's question, source paper and existing task.
2. Determine whether the task is a new comparison or the named frozen benchmark. Route the frozen benchmark to `nnpdf-reproduce-benchmark`.
3. Select the locally implemented backend using [execution](../../../skills/references/execution.md), section “Capabilities and task selection”. The W+jet multi-PDF extension is available only when its config and registered backend are present in this checkout.
4. For a changed study, create a new task config. Keep reference quantities only when they apply to the new inputs. Record an empty expected-value mapping for an exploratory comparison without a published numeric target.

Read [physics conventions](../../../skills/references/physics-conventions.md), sections “Data and theory” and “Correlated comparisons”, when fixing statistical choices. Carry unresolved physics choices to the user only after extracting the information available in the specified sources.

## Execute the supported task

Assign `task` to the selected config. Run `doctor` and `plan`, prepare its pinned assets, and run it through the CLI:

```bash
physics-agent plan "$task"
physics-agent prepare "$task" --assets-dir data --offline
physics-agent run "$task" --assets-dir data --runs-dir runs
```

Use the preparation branch in the execution reference when the cache is incomplete. Keep scientific settings fixed during environment or asset repairs.

## Validate the comparison

Read the returned run's status and `result.json`, followed by the summary and the relevant data rows.

- Verify that all PDF predictions use the same ordered bins, theory setup and experimental covariance for the intended controlled comparison.
- Check the retained indices; default fit cuts can differ from the requested all-bin study.
- Check the centre, replica count and uncertainty prescription. Compute replica spreads around the replica mean, even when the plotted centre is member 0.
- Inspect native comparison and covariance checks that were actually run. An emitted runcard alone is not an executed cross-check.
- Keep experimental error bars, PDF bands and the covariance used in chi-squared distinct.
- For the multi-PDF backend, inspect `chi2_summary.csv`, `data_theory.csv` and `pdf_ratio.csv`, then follow the paths in the result to per-set arrays and native checks.

## Interpret and finish

State central chi-squared, the number of retained data points and chi-squared per point. Locate the largest changes using the saved bin values. Treat changes relative to diagonal experimental errors as descriptive diagnostics; correlated conclusions use the full covariance.

Before interpreting fit quality, check whether each PDF fit included the measurement and which bins. A smaller chi-squared on one dataset or a narrower PDF band does not by itself rank global PDF quality.

Deliver the requested figures, tables and physics answer. Use `nnpdf-report-results` when a fuller report is requested, or `nnpdf-recover-run` for a remaining failure.
