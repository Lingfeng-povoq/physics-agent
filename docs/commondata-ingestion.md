# Publication table to a native data–theory comparison

Use this route when the experiment supplies data and enough error information
to define the comparison, and when a released FK or compatible calculation
covers the same observable. The tested example uses H1+ZEUS inclusive
neutral-current positron–proton DIS at a 920 GeV proton beam energy. The
dimensionless reduced cross section is reported at 485 `(x, Q², y)` points.
The configured native selection keeps 377 points.

## Input and binding

1. Record the release resource, table and hash. For the example the source is
   the original HERAFitter table (index 105) distributed in CERN xFitter. The
   versioned URL and SHA-256 are in the [example configuration](../examples/configs/hera-ncep-920-ingestion.json).
   The collaboration supplementary page and Table 10 document the measurement.
   [H1+ZEUS data release](https://www.desy.de/h1zeus/herapdf20/) · [paper](https://arxiv.org/abs/1506.06042v3)
2. Convert the saved bytes into a new local CommonData directory. Preserve
   units, central values, kinematics and physical bin boundaries when supplied.
   This measurement already gives point-valued reduced cross sections, so
   kinematic edges are null and the normalization factor is one. `points.csv`
   links each physical source line to the zero-based original ID and one-based
   native entry. Use the installed syntax from the
   [data implementation guide](https://docs.nnpdf.science/tutorials/data-implementation.html)
   and [CommonData format](https://docs.nnpdf.science/data/commondata.html).
3. Map every uncertainty column to a documented role. The example keeps
   statistical errors as ADD/UNCORR, one systematic as MULT/UNCORR and
   162 published correlated plus seven procedural MULT modes with the
   registered `HC_*` names. The subtotal `ignore` would double count
   uncertainties if included as a mode. Values stored in CommonData are the
   signed percent shifts multiplied by the measured central value and divided
   by 100. Preserve consistent names for sources shared across measurements.
4. Resolve the generated data through a dedicated validphys profile with
   the overlay first. The installed package remains available for compiling
   default cut rules involving other measurements. Target files must exist
   locally, and the loaded paths and hashes are checked. Native covariance
   and FK convolution use the [registered single-dataset API](dataset-comparison.md#compare-a-registered-nnpdf-dataset).
5. Verify the published observable, units, beam and point order against the
   table that actually ran. Here the pinned PineAPPL FK for
   `HERA_NC_318GEV_EP-SIGMARED` provides the coordinates and the embedded
   DIS observable card. Both the FK limits and the `XSHERANC` card match
   the 485 published coordinates exactly. The native profile selects theory
   `40000001`; the FK contains a historical hard-theory card with ID
   `405`. Record both identities and the settings actually present.
   Check original and cut FK indexes, normalization, the native operation
   and required corrections. [validphys cuts](https://docs.nnpdf.science/vp/filters.html)

## Run the worked example

With the existing NNPDF 4.1.6 environment, set `LHAPDF_DATA_PATH` to the
prepared grid directory and set the numerical thread counts to one. Use a
new output directory and the published `NNPDF40_nlo_as_01180` set. The
theory resource root holds `theory_40000001/fastkernel`. The evidence package
contains the exact FK and the separate, more detailed resource-bounded
replay instructions.

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
cfg=examples/configs/hera-ncep-920-ingestion.json
python examples/data-ingestion/convert.py --config "$cfg" \
  --raw "$release_file" --output "$study/rebuilt"
python examples/data-ingestion/run-native.py --config "$cfg" \
  --overlay "$study/rebuilt" --theories "$theory_root" --output "$study/native"
python examples/data-ingestion/check-fk.py --config "$cfg" \
  --points "$study/rebuilt/points.csv" --comparison "$study/native/comparison.json" \
  --fk "$theory_root/theory_40000001/fastkernel/HERA_NC_318GEV_EP_SIGMARED.pineappl.lz4" \
  --output "$study/fk-binding.json"
```

Use `run-native.py --installed` instead of `--overlay` to evaluate the
installed release in a separate process. Save its actual input files as the
reference for `verify.py`. That verifier accepts both native results and
the raw package. It independently reads all columns, rebuilds the
fixed-`t0` covariance, solves the Gaussian quadratic form for every member,
checks axes and records the principal inputs and diagnostics in an NPZ.
`check-axis.py` checks the production comparison's response to a permutation,
a wrong dataset identity, a wrong prediction point and a wrong covariance
point. `plot.py` reads the verified arrays for the cross-section and ratio
panels.

## Interpretation and scope

The experimental matrix uses the published absolute statistical errors.
Multiplicative sources use the fixed member-0 prediction of the same
released PDF for every evaluation. The member-0 theory curve and the
population standard deviation of replicas 1–100 are shown together. The
PDF spread is separate from the experimental metric. The comparison
uses one HERA channel that participates in the NNPDF4.0 global analysis.
It checks data ingestion and numerical compatibility under the specified
settings. The checks use an existing hard kernel. Other formats,
asymmetric or constrained datasets, multidataset covariance and other
hard processes require a suitable conversion and validation for their
own physical definitions.
