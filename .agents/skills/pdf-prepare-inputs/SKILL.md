---
name: pdf-prepare-inputs
description: "Resolve and check published/internal PDFs, data, cuts, covariance, theory kernels and fit inputs for a parton-distribution study. Use when actual inputs are missing, ambiguous or changed; reuse already verified assets."
---

# Prepare PDF inputs

Use [native resource discovery](../../../docs/native-execution.md) for installed commands and minimum route assets. Verify loadable data and the task's actual files independently of dependency imports.

Prepare only what the selected calculation consumes:

- PDF: source/release, hadron, evaluator/grid, flavour IDs, native x and Q support, complete member IDs, error type and CL. Do not infer member semantics from a set name.
- Data: registered identity/version/variant, observable, units, bin/point IDs, selection, and the experimental source policy for the registered variant. For a joint comparison, identify shared named types and dataset-local types. Record the reference PDF/member when using fixed t0.
- Theory: kernel/grid identity, order, alpha_s, heavy flavours, masses, scales, corrections and compatibility with data/PDF. Record intentional variations.
- Fit/update: prior and its fit participation, new information, evolution resources, train/validation/assessment separation.

Use local assets first; fetch from official or authorized sources only within the task's policy. Use native metadata/loaders and the existing [tool routes](../../../skills/references/execution.md) for provenance and range/axis checks. A local installed library is not proof that the required grids or FK tables exist.

For [polarized fits](../../../docs/pdf-polarized-fitting.md), match each FK operand, target and correction to its cut data. Resolve the polarized t0 and both unpolarized boundary roles explicitly. Verify the published EKO polarization flag and axes.

For a publication table, use the [CommonData ingestion route](../../../docs/commondata-ingestion.md). Pin original bytes and source version, declare every error column's role and preserve publication row IDs through cuts. Write a project-local overlay, verify the provider's actual paths and hashes, and bind the published observable and kinematics to the FK rather than relying on a row count.

For [inconsistent closure](../../../docs/pdf-inconsistent-closure.md), resolve selection by uncertainty treatment and label. Preserve signed modes and shared names across measurements, then verify the exported files and actual native readback against the requested scaling.

For [LUX/QED resources](../../../docs/pdf-qed-fitting.md), verify selected cache filenames and source-PDF identities by member. Bind F2, FL, couplings, precision and each EKO to its actual scale and flavor axes, then record gamma versus xgamma at each interface.

For conversions, verify units, axes and representative source values. For [PDF representation conversions](../../../docs/pdf-representation.md), also verify CL and member 0 before registering a distinct output identity. Do not invent missing correlations, flavours or uncertainty members. A central-value evaluator is not an uncertainty ensemble or a fitting backend.

For an [alpha_s bundle](../../../docs/pdf-alpha-s.md), confirm the variation releases, member-level alpha_s tables and effective running at the relevant scales.

Return usable input locations/identities, relevant settings, transformation and selection mapping, and specific missing dependencies. Read only the relevant [physics conventions](../../../skills/references/physics-conventions.md). Do not copy a previous case's physics settings to repair availability.
