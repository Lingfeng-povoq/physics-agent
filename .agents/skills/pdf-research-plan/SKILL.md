---
name: pdf-research-plan
description: "Decomposes parton-distribution research questions into reusable scientific steps and selects methods, inputs and tools. Use for a new PDF study, a supplied paper reproduction, a question spanning several stages, or a change that affects downstream work. Single-stage tasks can use their stage skill directly."
---

# Plan a PDF study

## Establish the question

Extract the physical question, requested deliverable, supplied literature or benchmark, and existing evidence. Distinguish explanation, prediction, comparison, data impact and PDF determination. Keep the researcher's chosen target; select methods and supporting sources without replacing that target with a familiar example.

Resolve the hadron or beam, observable or PDF quantity, relevant kinematics, varied inputs, fixed assumptions and uncertainty definition. Ask only about an unresolved choice that changes the scientific question after using the supplied materials.

For a conceptual question, develop the needed theory argument and citations; do not create a numerical pipeline unless it answers a necessary part of the question.

## Decompose by dependencies

For a multi-step calculation, use the [study record](../../../skills/references/study-record.md) to record inputs, dependencies, outputs and completion checks. Select only the needed steps:

| Required work | Stage skill |
| --- | --- |
| Resolve data, PDF representations and theory assets | pdf-prepare-inputs |
| Evaluate distributions, derived quantities or observables | pdf-compute-predictions |
| Estimate uncertainties, agreement, correlations or sensitivity | pdf-statistical-analysis |
| Determine or update PDFs from data | pdf-fit-and-update |
| Check numerical/physical claims or a reproduction target | pdf-validate-results |
| Explain evidence and deliver the answer | pdf-report-results |

A fit supplies PDFs to subsequent predictions; a data-impact study may require predictions before an update and after it. Reuse completed inputs. When an input changes, revisit its dependent steps. Use pdf-recover-run only for unfinished execution.

## Bind steps to tools

For each step, inspect the [execution routes](../../../skills/references/execution.md): existing project adapter, native NNPDF API/runcard, or a required implementation. Choose the route that implements the scientific method. Absence of an example config does not make the scientific task unsupported by NNPDF.

When implementation is needed, identify its interface, official method/source and a small meaningful numerical check; perform the necessary development within the task's authorization. Preserve the original research objective. Do not substitute an unrelated existing benchmark.

Record assumptions, estimated resources and reference tolerances before inspecting target-dependent results. Preserve supplied access policies and budgets; reuse existing authorization.

## Continue to the result

If execution was requested, carry out the selected steps and update the study record as evidence arrives. Planning is complete when every required output has an input and method, with concrete unresolved dependencies identified. The research task is complete when the requested answer is supported, or a specific missing input, access or unresolved method prevents further progress.
