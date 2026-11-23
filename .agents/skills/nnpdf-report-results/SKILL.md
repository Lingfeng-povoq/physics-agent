---
name: nnpdf-report-results
description: "Interprets saved physics-agent parton-distribution analysis results and writes an evidence-linked physics report. Use to explain existing PDF/data-theory plots, chi-squared and uncertainty comparisons, or summarize a completed run. Reads the requested run without automatically repeating calculations. Handles parton distributions, not document-PDF editing."
---

# Interpret and report PDF research

## Select the evidence

Resolve the intended run from the user request and available task identity. Read its compact status and result first. For a benchmark, follow `workflow.json` to the actual calculation, native and acceptance directories, including reused evidence.

Then read only what the question needs: task settings, relevant CSV rows, metadata, checks and figures. Read [physics conventions](../../../skills/references/physics-conventions.md) for the quantities being interpreted and [execution](../../../skills/references/execution.md), section “Result entry points”, for artifact locations.

Treat earlier chat summaries as pointers. Tie numerical statements to the selected saved result. If the user supplies only plots or a pasted report, explain what those support and identify additional files only when needed for the requested claim.

## Extract the physics

1. State the observable or PDF quantity, process, scale, units, PDF sets and the inputs held fixed.
2. Quantify the requested differences using numeric tables. Identify the associated x region or bins and the comparison's denominator.
3. Explain the uncertainty shown: member-0 centre, replica spread or quantiles, experimental diagonal bars, and the covariance used for chi-squared.
4. For data comparisons, state central chi-squared, retained data count and chi-squared per point. Keep replica chi-squared summaries separate.
5. Establish fit participation from the relevant paper/data selection before interpreting agreement as predictive performance.
6. Distinguish numerical cross-checks, published-reference acceptance and fresh host-session evaluation. Record the level actually supported.

A visible band narrowing measures reduced quoted uncertainty under its prescription. A small difference in chi-squared has no automatic significance conversion. Predictions using released grids do not establish that their global fit was reproduced.

## Write the requested report

Use the user's language; for this project, default to Chinese prose with standard physics notation. Organize the answer around the scientific question:

- result and its physical meaning;
- essential settings and definitions;
- quantitative table and the figures needed to assess it;
- validation evidence and limitations material to the conclusion;
- reproducible task/run references.

Keep program-generated `report.md` intact. Put a new interpretive report beside it under a distinct name such as `interpretation-zh.md`, or in the requested report directory. Use existing outputs for interpretation-only requests. If an extra calculation is required, identify the exact question it resolves and route to the relevant calculation skill.

## Finish

Check units, captions, denominators, rounding and links against the saved evidence. Preserve distinctions between measured results, cited external facts and inference. Stop when the user's question is answered; do not turn a completed report into another deployment audit.
