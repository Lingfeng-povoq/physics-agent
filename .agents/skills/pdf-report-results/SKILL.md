---
name: pdf-report-results
description: "Interprets parton-distribution research evidence and produces a physics answer or report. Use for existing PDF or observable plots, data comparisons, uncertainty and fit/update diagnostics, literature reproduction results, or synthesis of a completed study. Interpretation alone does not require rerunning calculations."
---

# Interpret and report PDF research

## Select the relevant evidence

Resolve the question and intended study from the user, task identity and available outputs. Read compact results first, then only the settings, tables, metadata, checks and figures needed for the claim. Follow recorded paths to reused evidence.

For unfamiliar outputs, use the [execution reference](../../../skills/references/execution.md). Read the relevant [physics conventions](../../../skills/references/physics-conventions.md) when interpreting quantities. A pasted report or plot can support an explanation; request additional arrays only when needed for a specific numerical claim.

## Build the physical answer

1. State what was studied: distribution or observable, hadron/process, kinematics, inputs varied and assumptions held fixed.
2. Quantify the requested change with saved values, including the denominator, units and relevant x regions or bins.
3. Explain the uncertainty representation, centre and interval; distinguish PDF, experimental, theoretical and numerical contributions.
4. For data comparisons, explain the covariance/likelihood and relevant fit participation. For determinations or updates, explain the prior, method, diagnostics and supported inference.
5. Connect the pattern to a physical mechanism when evidence supports it. Distinguish a demonstrated sensitivity from an inferred explanation or a proposed follow-up.
6. State which numerical, physical and reference checks were actually completed.

A narrower quoted band alone does not establish a better global determination. A chi-squared difference has no automatic significance conversion. Predictions from existing PDFs do not establish that their fit was reproduced.

## Deliver in the requested form

Use the user's language and requested level of detail. Default to Chinese prose with standard physics notation. Lead with the answer, followed by essential settings, quantitative evidence, material limitations and reproducible references.

Include only figures/tables that help assess the conclusion. Keep generated numerical reports intact; save a new interpretive report under a distinct name when a file is requested or needed for the study.

Use existing outputs for interpretation-only requests. If a new calculation is required, state the precise question it resolves and route it to the appropriate stage skill. Do not create a full numerical workflow for a conceptual explanation.

## Finish

Check units, captions, denominators, rounding and citations against the selected evidence. Give the actual achieved scope and unresolved scientific issues. Stop once the requested question is answered; do not turn a completed report into another deployment audit.
