---
name: pdf-compute-predictions
description: "Computes quantities from parton distributions using a suitable NNPDF/LHAPDF API, runcard or scientific adapter. Use for f or xf curves, flavour combinations, moments, parton luminosities, structure functions and cross-section predictions, including scans over PDF sets or theory settings."
---

# Compute PDF-dependent quantities

## Define the calculation

Take the prepared inputs and requested quantity. State the mathematical definition, independent variables, units and normalization before selecting a tool. Read [physics conventions](../../../skills/references/physics-conventions.md) for the quantities involved.

Select the relevant calculation:

- Distributions or flavour combinations: define f versus xf, basis, coefficients, x grid and Q convention.
- Moments or luminosities: define integrand, channels, beam energy, integration range and any rapidity restriction. Track numerical integration and uncovered tails.
- Structure functions or cross sections: match the hard kernel, perturbative settings, scales, corrections, fiducial definition and retained data bins.

For a controlled comparison, vary only the intended inputs. Record any requested differences in theory assumptions. Choose member evaluation according to the set's actual error representation and the downstream statistic.

## Select and run the implementation

Use the [execution routes](../../../skills/references/execution.md). Prefer an existing verified adapter when it covers the request; otherwise use a suitable native provider/API or build the needed reusable calculation. Inspect the installed interface and official implementation for an unfamiliar operation.

For finite-range moments, inspect the [member-resolved moment tool](../../../docs/pdf-moments.md). Set the order, flavour coefficients and domain from the scientific question; retain its member outputs and tail diagnostics.

For local PDF points or ratios, use [`LHAPDFEnsemble`](../../../docs/pdf-derived.md#direct-lhapdf-evaluation) with explicit PDG coefficients, f or xf, x and Q, and signed or native positivity. Stay within each member's Q range and declare any native x extrapolation. `moment_ratio` integrates both operands separately. Save its member operands and quotients, input provenance, denominator diagnostics and convergence evidence.

For [pp luminosities](../../../docs/pdf-luminosity.md), use `LHAPDFEnsemble.luminosity()` with explicit ordered PDG pairs and weights, beam energy, mass, Q, rapidity and normalization. Use the same member in both beams. Check the native channel's actual flavour content and domain before choosing validphys. Retain the actual backend, member values, two-beam x ranges and per-member quadrature estimates. Use aligned `divide()` for energy ratios.

For [registered data–theory comparisons](../../../docs/dataset-comparison.md#compare-a-registered-nnpdf-dataset), use `prepare_nnpdf_dataset` and `compare_nnpdf_dataset`. Declare the registered variant, theory, corrections, shared observable unit and cuts. Keep the original point IDs and all native member labels with the predictions and covariance.

Preserve the supplied task or create a separately named runcard/script for changed physics. Verify a representative point or small calculation before a new or adapted method is used at scale. Check dimensions and known limits; a toy calculation validates implementation only, not the requested full study.

Execute within the task's resource policy. Save the exact configuration, input identities, actual commands, run status and output locations. Keep every evaluated member associated with its set and bin/grid indices.

## Deliver numerical predictions

Save central/member predictions and the metadata needed for uncertainty propagation. A central-member prediction and an ensemble-average prediction are distinct when the observable is nonlinear in PDFs; retain the declared definition.

Check finite values, physical domain, units and ordering. For integral quantities, retain convergence evidence and the treatment of uncomputed regions. A requested quantity should not be silently replaced by the nearest quantity supported by a plotting function.

Pass predictions to pdf-statistical-analysis when uncertainty or data agreement is needed, and to pdf-validate-results for the chosen scientific checks. Use pdf-report-results to answer the question from the resulting evidence.
