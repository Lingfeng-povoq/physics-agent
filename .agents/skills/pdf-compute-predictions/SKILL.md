---
name: pdf-compute-predictions
description: "Compute PDF-dependent quantities with the existing project and NNPDF/LHAPDF interfaces: f/xf, flavour sums and ratios, moments, pp parton luminosities, structure functions and data-theory predictions. Use for numerical predictions, not a new fit or document PDFs."
---

# Compute PDF-dependent quantities

Fix the quantity, units, x/Q or observable domain, member prescription and varying inputs. Use the matching entry below before implementing another solver. Full arguments, examples and output schemas are in the linked tool docs; read only the relevant entry.

| Scientific operation | Entry point and contract |
| --- | --- |
| Native PDF curves, non-linear basis, log-x derivative or differential luminosity | [validphys runcard and native grids](../../../docs/native-pdf-analysis.md) |
| PDF points, combinations, ratios | [lhapdf_derived.LHAPDFEnsemble.point / point_ratio](../../../docs/pdf-derived.md#direct-lhapdf-evaluation) |
| Finite-range moments, ratios of moments | [LHAPDFEnsemble.moment / moment_ratio](../../../docs/pdf-derived.md#direct-lhapdf-evaluation), or [physics-agent moments](../../../docs/pdf-moments.md) for a saved task |
| pp parton luminosity | [LHAPDFEnsemble.luminosity(Luminosity(...))](../../../docs/pdf-luminosity.md) |
| Registered dataset, FK predictions and fixed covariance | [nnpdf_comparison.prepare_nnpdf_dataset / compare_nnpdf_dataset](../../../docs/dataset-comparison.md#compare-a-registered-nnpdf-dataset) |
| Converted publication table with matching FK | [Local CommonData with native cuts and fixed t0](../../../docs/commondata-ingestion.md) |
| Joint predictions for registered datasets | [nnpdf_joint_comparison.compare_nnpdf_datasets](../../../docs/dataset-comparison.md#compare-registered-datasets-jointly) |
| Other quantities or sources | [native provider or minimal extension](../../../skills/references/execution.md) |

All Python tool modules are under `physics_agent.tools`. For ratios of aligned observables use `lhapdf_derived.divide`; statistics are in pdf-statistical-analysis.

Keep f/xf and Q/Q² explicit. Integrate each operand of a moment ratio separately. For luminosities declare ordered PDG pairs, weights, beam energy, Q, rapidity and normalization; use the same member in both beams. Do not silently add beam symmetries or change the domain. For registered data, declare variant, theory, corrections, units and original point selection.

Use signed/native positivity as intended, check PDF support and declare extrapolation. Reuse native interpolation and convolution; extend only the missing operation. A supported interface is not proof every input combination has been tested.

Run the necessary calculation; check a small representative case for new methods. Save member outputs, provenance, actual backend, units, convergence and relevant diagnostics. Continue to statistical analysis/validation/report only where the requested claim needs them.
