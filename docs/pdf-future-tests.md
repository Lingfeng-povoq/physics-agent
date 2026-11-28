# Retrospective Future Tests with released fits

A Future Test compares a PDF fitted without a measurement against that
measurement. A later nested fit provides an in-sample comparison. Match the
actual archives and their data membership before interpreting the two scores.
Shared tuning and preprocessing make this a retrospective test under a fixed
method. [NNPDF Future Test tutorial](https://docs.nnpdf.science/tutorials/futuretests.html) · [NNPDF4.0 methodology](https://doi.org/10.1140/epjc/s10052-022-10328-7)

## Bind the inputs

- Prefer official fit archives with a runcard, a training input lockfile, actual
  filtered datasets and postfit LHAPDF grids. Map registered aliases and
  variants, then verify that the Past fit excludes the full measurement and
  that the Future fit contains it. Document the shared preprocessing, training
  reference and other choices. Compare actual training configurations and
  point masks before describing the fits as nested.
- Freeze a common original point axis, experimental data/error definitions,
  theory/FK, correction factors, cut source, fit IDs, all published members and
  the numerical tolerances. Use data-centred experimental covariance by default.
  A choice of fixed t0 belongs to both evaluations and needs an explicit
  common reference and stored reference predictions.
- The [worked contract](../examples/future-test/contract.json) uses the
  official PreHera and PreLHC NNLO archives, their matched theory 200 and
  the legacy HERA NC 920 GeV proton-beam positron reduced cross section.
  It uses the actual PreLHC `FKMASK` for both predictions, which selects
  377 out of 485 released points. The historical filtered kinematics and
  cross sections agree point by point with the loaded CommonData. Each
  ensemble includes 100 released error replicas. The released member-0
  headers say `PdfType: replica`. Member indices and the native Stats
  contract establish its central role, and both published headers are retained.

## Statistical definitions

For replicas, validphys 4.1.6 uses
`np.cov(th.error_members, rowvar=True)` in `pdferr_plus_covmat`. The scale
is the sample covariance of individual theory predictions with denominator
\(N-1\). The covariance of the estimated mean would have an additional
\(1/N\) factor. Member 0 is excluded. All off-diagonal elements are retained.
In the comparison use \(C_{\rm tot}=C_{\rm exp}+C_{\rm pdf}\) and solve
the same residual with each matrix. Also report the score at the member mean.
The PDF sample matrix can be rank deficient; the experimental and total
matrices must support the stated Gaussian quadratic form. [Provider in NNPDF 4.1.6](https://github.com/NNPDF/nnpdf/blob/4.1.6/validphys2/src/validphys/covmats.py)

For several measurements, preserve shared named experimental systematic
sources with the [joint native data route](dataset-comparison.md#compare-registered-datasets-jointly).
Construct each PDF's joint replica covariance with its own ordered member
axis over the combined points. Marginal group scores use principal
submatrices. This example executes one measurement.

## Use the example

The scripts in [examples/future-test](../examples/future-test) use the
prepared 4.1.6 environment. Download the two
[official archives](https://data.nnpdf.science/fits/fitdata.json) and put
the two small, exact pre-registered cards under `$refs` as
`210219-n3fit-FD17.yml` and `210219-n3fit-FD04.yml`. The evidence package
contains those exact files, the theory asset, raw comparison arrays, point
mapping and the complete commands with resource bounds.

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
tool=examples/future-test
python "$tool/inspect-fits.py" --archives "$official_fits" --references "$refs" \
  --contract "$tool/contract.json" --output "$stage"
```

Point `NNPDF_PROFILE_PATH` at an explicit profile with `nnpdf_share` set
to the prepared stage and `theories_path` to the directory holding
`theory_200/fastkernel`. Put `$stage/lhapdf` in `LHAPDF_DATA_PATH`.
Run the script with the committed contract and [runcard](../examples/future-test/runcard.yml).

```bash
python "$tool/run.py" --contract "$tool/contract.json" --runcard "$tool/runcard.yml" \
  --assets "$stage/training-membership.json" --output "$study/results/native"
```

Copy the actual CommonData inputs from the native identity file into
`$study/inputs/commondata`, the membership manifest into `$study/inputs`,
and the historical filtered data file into `$study/inputs/fit-cards`.
Run `verify.py --inputs "$study/inputs" --native "$study/results/native"
--contract "$tool/contract.json" --output "$study/results/checks.json"`.
The verifier uses NumPy/SciPy on these inputs and the saved arrays. From
`$study`, call `native-report.py --no-net -o results/native-html
/path/to/examples/future-test/runcard.yml` for the native validphys report.

## Interpret the differences

Compare both centres in the fixed \(C_{\rm exp}\) metric to quantify how
the predictions changed. Comparing the experimental and total scores for
one centre instead changes the precision matrix. The replica split is a
finite-ensemble diagnostic that leaves member 0 and the complete main
ensemble fixed. A single channel cannot establish general calibration or
the causal effect of each measurement added to a nested global fit.
