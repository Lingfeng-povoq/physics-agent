# Existing executable cases

These profiles describe specific calculations already implemented or delivered. They supply concrete configurations and acceptance settings after a study has been identified. They do not define the domain skills or the universe of PDF questions the agent may address.

## Published PDF curve example

- Adapter: `pdf_compare`; configuration: [nnpdf40-vs31.json](../../configs/nnpdf40-vs31.json).
- Current implementation: individual flavour IDs, Monte Carlo sets, xf values, member-0 centre, validphys population standard deviation (`ddof=0`) and separately recorded quantiles.
- The first PDF is the fixed normalization denominator. A normalized band does not propagate uncertainty in both sets.
- Outputs include `pdf_values.csv`, `pdf_inputs.json`, ratio/uncertainty plots and direct LHAPDF/validphys numerical checks.
- Preserve `reference_validation: not_assessed` when no quantitative reference target was supplied. A new study can use a different native operation or adapter instead of inheriting this example's limits.

## Single-dataset calculation and frozen reproduction

- Adapter: `dataset_chi2`; configuration: [atlas-wplus-jet.json](../../configs/atlas-wplus-jet.json).
- Frozen target: [nnpdf-wplus-jet-v1](../../benchmarks/nnpdf-wplus-jet-v1/README.md). Read its contract for all exact pins, reference values and tolerances.
- This case uses `ATLAS_WJ_8TEV_WP-PT`, legacy data, theory 200, QCD correction and all 16 bins. The explicit all-point mask implements this study's cuts choice.
- Its statistics use member 0, 100 replicas, population replica spread, experimental covariance, `use_t0=false` and no added PDF/theory covariance. These are case settings, not universal defaults.
- Ordinary output contains data/theory tables, replica chi-squared, covariance/prediction arrays and a native runcard. The runcard alone is not evidence of native execution.

For the complete frozen target, use the dedicated controller:

```bash
physics-agent benchmark nnpdf-wplus-jet-v1 --repository-root . --assets-dir data --runs-dir runs --offline
```

Use offline mode only with prepared assets; follow the study's preparation policy otherwise. Require all seven task/environment/assets/calculation/native/acceptance/report stages and the frozen checker. Read actual `workflow.json`, `grade.json` and report paths. A plain `run` alone does not establish complete acceptance.

For an incomplete controller run, read [resume semantics](../../docs/resumable-workflow.md) and use supported `physics-agent resume <workflow-directory> --repository-root . --offline`. It creates a new attempt and validates evidence before stage reuse; retain referenced source directories.

## Multi-PDF data comparison extension

The WSL branch `wjet-pdf-comparison-v1` supplied the optional `dataset_compare` backend and `configs/nnpdf-wplus-jet-pdf-comparison-v1.json`. Check for the actual config, `src/physics_agent/tools/dataset_compare.py` and local schema support before using it. They are not guaranteed to be in the checkout containing these skills.

This extension compares 2–4 pinned MC sets on the same W+jet data/theory/covariance setup. It uses member 0 and 100 replicas per set, unshifted predictions and experimental diagonal bars; per-set native comparisons execute internally.

Read `chi2_summary.csv`, `data_theory.csv`, `pdf_ratio.csv` and the per-set arrays/check paths in `result.json`. Both calculation and native comparison share validphys QCD convolution; preserve that validation scope.

If the extension is absent, choose a native validphys/API route or integrate the needed backend. A different process, number of sets or error representation needs its own suitable operation/configuration; do not coerce it into this extension.
