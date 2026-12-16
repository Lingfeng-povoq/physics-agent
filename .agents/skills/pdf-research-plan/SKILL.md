---
name: pdf-research-plan
description: "Choose the scientific method and necessary steps for a new parton-distribution (PDF) study or paper reproduction. Use for multi-stage work or a changed scientific objective; skip for an already specified single operation or document-PDF tasks."
---

# Plan a PDF study

1. Fix the researcher's question, target, requested output and claim. Extract the hadron/process, observable, kinematics, units, inputs varied and held fixed, uncertainty/likelihood and reference precision from the supplied sources. Ask only about unresolved choices that materially change the study.
2. Select only the necessary operations. Conceptual questions can end with a derivation; interpretation can start from existing results.
3. Choose the implementation for each required calculation from the [tool routes](../../../docs/references/execution.md). Check the matching tool's scientific contract before writing code. A missing example is not a missing capability.
4. For work spanning dependencies or sessions, use a compact [study record](../../../docs/references/study-record.md): input, method, output, check and status per step. This is not a CLI task JSON. Set meaningful validation tolerances before checking target results.

If a second judgment can change a decision, choose only the relevant [responsibility](../../../roles/README.md). Check authorization, available capabilities, information access and dispatch budget. Freeze the question and minimum assurance before handing off. Leave training to the numerical controller.

| Need | Skill |
| --- | --- |
| Resolve inputs | pdf-prepare-inputs |
| Predictions, integrals, luminosities | pdf-compute-predictions |
| Errors, agreement, sensitivity | pdf-statistical-analysis |
| Posterior update or new fit | pdf-fit-and-update |
| Scientific checks | pdf-validate-results |
| Physical interpretation | pdf-report-results |
| Interrupted execution only | pdf-recover-run |

For a [Future Test](../../../docs/pdf-future-tests.md), resolve and check released fit archives before proposing new training. Prove experimental holdout by normalized dataset and actual cut identities. Fix the held-out units, evaluation point axis, common covariance, ensemble members and numerical checks before scoring.

For a [controlled inconsistent closure](../../../docs/pdf-inconsistent-closure.md), fix the generating law, outer draw, uncertainty sources and amplitude scales before training. Use a matched consistent fit and one evaluation covariance for both arms.

For a [native QED fit](../../../docs/pdf-qed-fitting.md), match the perturbative theory, both EKO operators, public LUX and t0 roles and fit data before fixing the member plan. Identify the LUX iteration and whether additional errors belong in it.

A data-impact question may need predictions before and after an update. A fit feeds later predictions. Reuse matching evidence and revisit dependent work when assumptions change.

If execution is requested, continue through the necessary steps within existing authorization. Do not stop at a plan or substitute a familiar benchmark. Finish with the requested result or a concrete unresolved dependency.
