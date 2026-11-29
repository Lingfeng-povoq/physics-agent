# PreHera / PreLHC and the 13 TeV gg luminosity

This case compares the published PreHera and PreLHC postfit ensembles. It
reuses the 4.6a HERA predictions and point axes and computes new gluon and
gg luminosity values, including their rapidity covariance and their
within-ensemble correlations with the HERA predictions.
See the [study plan](PLAN_ZH.md) and [settings](study.json).

Run from an existing NNPDF 4.1.6 / LHAPDF 6.5.6 environment with the
published postfit directories registered under `PDF_ROOT` by their actual
fit names and `PRIOR_46A` pointing to the accepted 4.6a evidence or the
packed subset. The output directory must be new.

```bash
bash examples/prehera-prelhc/reproduce.sh "$PDF_ROOT" "$PRIOR_46A" "$NEW_OUTPUT"
```

Use `--short` as a fourth argument for the 125, 1000 and 3000 GeV
replay with the same 101 members per fit and the same numerical checks.
The pinned 4.6a membership ledger binds every postfit grid. Its archive
URLs, lengths and checksums are in the 4.6a input manifest and the 4.9
evidence package. For reconstructing the LHAPDF directories from public
fit archives, use the existing [fit inspector](../future-test/inspect-fits.py)
and the 4.6a fit cards as described in the
[Future Test execution guide](../../docs/pdf-future-tests.md).

Each original ID-0 grid has a historical `PdfType: replica` header. The
strict project reader requires `central` at ID 0. The case creates local
copies with the corrected first line, compares central evaluations with
the original LHAPDF grids and checks all other member hashes against the
archive ledger. The `calculation/lhapdf` staging directory references the
immutable public grids. The numerical results in `calculation/*.npz` can
be read independently.

The primary luminosity uses the verified validphys `gg` kernel with
knot-split integration. An independent log-(x_1) Gauss quadrature uses
the same LHAPDF interpolator and checks integration for all members at the
three probe masses. The report describes PDF uncertainty at fixed
`Q=M`, fixed order and fixed central inputs. It excludes hard coefficients,
scale variation and variation of alpha_s.
