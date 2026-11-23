---
name: nnpdf-compare-pdfs
description: "Compares released parton distribution functions with the physics-agent pdf_compare backend: xf(x,Q), flavour curves, central ratios and Monte Carlo PDF uncertainty bands. Use for NNPDF/LHAPDF distribution comparisons at specified x and Q. Cross-section data comparisons use nnpdf-compare-data; document PDFs are outside this skill."
---

# Compare released PDFs

## Establish the comparison

1. Work in the physics-agent repository. Start from `configs/nnpdf40-vs31.json`; preserve it as a working example and create a separately named config for a changed question.
2. Resolve PDF set identifiers, perturbative order, alpha_s, Q in GeV, flavour IDs, x range and the reference set. The first PDF in `inputs.pdfs` is the plotting denominator. Record intentional differences in theory assumptions.
3. Use the user-specified paper and target when supplied. Ask only for an unresolved choice that changes the physics; infer routine presentation details and state them.
4. Check the local task contract. This backend accepts Monte Carlo sets and individual flavour IDs. Derived flavour combinations, luminosities, Hessian errors or fitting require a validated extension.

Read [PDF conventions](../../../skills/references/physics-conventions.md), sections “PDF values” and “Ensemble statistics”, when choosing or explaining these quantities. Read [execution](../../../skills/references/execution.md) for a first use of this checkout or an interface mismatch.

## Execute

After assigning `task` to the chosen config and activating the scientific environment:

```bash
physics-agent doctor
physics-agent plan "$task"
physics-agent prepare "$task" --assets-dir data --offline
physics-agent run "$task" --assets-dir data --runs-dir runs
```

Use `--offline` for an existing cache. For missing assets, follow the preparation branch in the execution reference. A successful `plan` establishes config validity; continue to the actual calculation.

## Inspect the result

Use the run directory returned by the command. Read `manifest.json` and `result.json` first, then the relevant rows of `pdf_values.csv` and set metadata in `pdf_inputs.json`.

Check:

- Q and x are within each set's declared range; requested flavours exist.
- The reported centre is member 0. Replica spread and quantile bands retain the task's definitions.
- Direct LHAPDF/validphys numerical checks passed.
- The ratio denominator and displayed band are labelled. A band divided by a fixed reference centre does not propagate uncertainty in both PDF sets.
- Fixed plotting limits have not hidden a feature present in the CSV.

## Deliver

Report the settings, selected x regions, changes in central values and uncertainties, and links to figures and numeric tables. Use `nnpdf-report-results` for a full interpretation or a report from an existing run. Preserve `reference_validation: not_assessed` when no quantitative paper target was supplied. Stop after the requested comparison is answered; use `nnpdf-recover-run` only for an unresolved execution failure.
