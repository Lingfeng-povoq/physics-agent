# Member-resolved pp parton luminosities

Use `LHAPDFEnsemble.luminosity()` on a locally installed proton PDF set.
The calculation requires the LHAPDF Python binding and SciPy. An audited
validphys adapter is used when the requested definition matches a native
channel.

## Define the observable

For centre-of-mass energy `E = sqrt(s)` and invariant mass `M` in GeV, set
`tau = M**2/s`, `Y = log(E/M)`, and

```text
x1 = (M/E) exp(y),    x2 = (M/E) exp(-y)
I = integral dy sum_(i,j) w_ij [x1 f_i(x1,Q)] [x2 f_j(x2,Q)]
dL/dM² = I/M²  [GeV^-2]
dL/dM  = 2 I/M [GeV^-1]
dL/dτ  = s I/M² [dimensionless]
```

The optional rapidity bounds intersect the physical interval `[-Y,Y]`. y
is defined relative to beam 1. Each explicit tuple `(i, j, weight)` describes
an ordered channel. Every term uses the **same** PDF member for both protons.
List `(21,21,1)` once for gg. To include both u-ubar beam assignments, list
`(2,-2,1)` and `(-2,2,1)`, or use `symmetric_pair(2,-2)`.
`qqbar_pairs((1,2,3,4,5))` is the two-order five-flavour sum.
All weights and multiplicities follow the request. Duplicate ordered pairs
are rejected. Finite signed weights are supported.

```python
import json

from physics_agent.tools.lhapdf_derived import LHAPDFEnsemble, divide
from physics_agent.tools.pdf_derived import member_correlation
from physics_agent.tools.pdf_luminosity import Luminosity, qqbar_pairs

pdf = LHAPDFEnsemble("NNPDF31_nnlo_as_0118", data_version=1, positivity="signed")
pairs = qqbar_pairs((1, 2, 3, 4, 5))
low = pdf.luminosity(Luminosity(13_000, 4_000, pairs))
high = pdf.luminosity(Luminosity(14_000, 4_000, pairs))
energy_ratio = divide(high, low, denominator_rtol=0.02, extreme_abs=10)
print(energy_ratio.ratio.as_observable().summary(replica_ddof=1))
print(member_correlation(low.members, high.members))
with open("lumi-ratio.json", "x") as output:
    json.dump(energy_ratio.as_dict(), output, indent=2, allow_nan=False)

weighted = Luminosity(
    14_000, 800, ((21, 2, 1), (3, -1, -0.35), (2, 21, 0.4)),
    Q_GeV=130, y_min=-0.8, y_max=0.25,
)
obs = pdf.luminosity(weighted, normalization="dL_dM")
print(obs.members.summary(), obs.definition["backend"])
```

Configure `LHAPDF_DATA_PATH` before the first LHAPDF call. Use explicit
mass nodes with `0 < M <= E` and any physical factorization scale within
the member grids. The default is `Q_GeV=M`. Other normalization names
are `dL_dM2` (default) and `dL_dtau`. A zero-width physical interval
gives zero on every member. For a mass scan, reuse the same loaded `pdf`
with one `Luminosity` per mass node.

## Domain and backend

- All nonzero-weight PDG IDs must exist on every member. Each member's Q
  range and both beams' x endpoints are checked before evaluation. The
  default rejects out-of-grid x. Explicit `extrapolation="native"` uses
  LHAPDF's x extrapolator over the original interval and lists each
  affected beam and member. Q always stays inside the member grid.
- `positivity="signed"` disables `ForcePositive` before evaluation.
  `"native"` retains each member's setting. The same loaded native members
  and settings are used on either calculation path.
- `backend="auto"` prefers the audited validphys 4.1.6
  `gridvalues.evaluate_luminosity` when the ordered terms exactly match
  a built-in channel, Q=M, and the effective rapidity interval is
  symmetric. The adapter uses the matching upstream parton kernel and
  integrates it at the requested mass with the shared diagnostic
  quadrature. `backend="validphys"` requires such a match.
- `pdfgrids.lumigrid1d` defines a regular linear/log mass grid, supports
  a symmetric `y_cut`, uses Q=M, and integrates directly in y with its
  fixed quadrature and `epsrel=5e-4`. It returns results on a member axis
  without individual quadrature estimates. The verification script calls
  it directly on matching definitions. The product interface preserves
  individual mass nodes and per-member estimates by reusing its native
  integrand with knot-split quadrature.
- Choose `backend="lhapdf"` to use the ordered-pair core directly. This
  is also the fallback for independent Q, asymmetric cuts, arbitrary
  weights and a differing flavour sum, or when the audited validphys
  version is unavailable. In validphys 4.1.6 the built-in `qqbar` sums
  quarks and antiquarks from ±1 through ±6. The five-flavour sum therefore
  uses the ordered-pair core, even on a grid where validphys would treat
  unsupported top flavours as zero.
- Both paths rely on LHAPDF for PDF interpolation. They integrate in y
  with SciPy QUADPACK, splitting at the interpolation knots for both
  beams. `epsabs` and `epsrel` apply to the integral `I`. Results
  include its error estimate and the estimate converted to the requested
  normalization. These are quadrature diagnostics in addition to the
  independent PDF-member spread.

The member identity, mapping, hashes and evaluation settings follow
[the direct LHAPDF interface](pdf-derived.md#direct-lhapdf-evaluation).
Returned `PDFObservable` records have the actual backend, convention,
kinematics, signed and zero members, and `convergence` keyed by member.
`divide(high, low)` propagates the aligned member ratios. Negative
luminosities and large signed quotients are retained. Exact zero
denominators yield undefined member ratios. Use the diagnostics on
`PDFRatio` before interpreting a spread or a quantile near a zero crossing.
Supported member statistics follow the PDF set's replica or ordinary
Hessian representation.

## Verification

[The independent verifier](../examples/check-pdf-luminosity.py) compares
frozen T1 member values, two equivalent validphys channels, and calculations
in x1 using `x2=tau/x1` and `dx1/(s*x1)`. It also checks a signed weighted
asymmetric channel and the Jacobians for the other normalizations.

```bash
PYTHONPATH=src python examples/check-pdf-luminosity.py \
  --pdf-path /local/pdfsets --t1-study /path/to/frozen/t1-b2-v1 \
  --output runs/luminosity-validation-v1
```

The directory passed to `--t1-study` contains the frozen `study.json`
and `run-004` with its member table, input receipts and tail record.
The default T1 selection includes the five required mass nodes and
supplementary lower-endpoint and tail checks. `--full-t1-scan` also
checks the historical plotting grid. `--phase native` runs the native
and independent x1 checks from the local PDF grids alone.
