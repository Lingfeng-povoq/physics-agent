# EKO PDF evolution and matching

Use the installed EKO/ekobox solver for nonpolarized spacelike QCD in
MSbar. The adapter consumes native `TheoryCard` and `OperatorCard`.
The supported perturbative orders are LO through NNLO with the
corresponding native matching order. This version uses equal
factorization and renormalization scales. The complete cards retain
the evolution method, pole or native MSbar mass scheme, masses,
matching ratios, αs reference and active flavour count, x grid,
interpolation, and solver settings.

## Calculate and apply

```python
from eko.io.runcards import OperatorCard, TheoryCard
from ekobox.cards import load

from physics_agent.tools.lhapdf_derived import LHAPDFEnsemble
from physics_agent.tools.pdf_evolution import prepare_operator
from physics_agent.tools.pdf_evolution_results import apply_operator, lhapdf_boundary

theory = TheoryCard.from_dict(load("theory.yaml"))
operator = OperatorCard.from_dict(load("operator.yaml"))
artifact = prepare_operator(theory, operator, "/path/to/eko-cache")
pdf = LHAPDFEnsemble("NNPDF40_nnlo_as_01180", positivity="native")
boundary = lhapdf_boundary(pdf, 1.65, 4, intrinsic_heavy=(4,))
evolved = apply_operator(artifact, boundary)
state = evolved.at(10.0, 5)  # a target explicitly present in the operator card
print(state.point({21: 1}, 0.01).members.summary())
```

The published set is evaluated on the source **only**, at its
declared Q and in its valid x range. A future fitted or custom
boundary can supply `BoundaryEnsemble` with an XF callable
`(member_id, pdg_id, x) -> xf`, a verified ensemble, active flavours,
support and provenance. Member IDs are original integers 0…N,
the PDG convention uses 21 for the gluon, and all active boundary
flavours must be supplied. Q is in GeV in the public API. Native EKO
application operates in f and labels its native results with Q² and
nf. Evolved results archive **f** at the solved nodes and convert
to **xf** only at the interface. Integration errors returned by
ekobox are diagnostics for the numerical operator contraction.

The output has a new ensemble identity bound to the original
identity, the actual sampled initial tensor, and the operator.
Replica/Hessian representation and member order remain intact.
Use `point`, `moment(Moment(...))` and `luminosity(Luminosity(...))`
on one evolved slice. They return ordinary `PDFObservable` records
with the existing member statistics. Interpolation in x uses
EKO's native polynomial interpolation. The slice is tied to one
solved Q and nf, with no interpolation in Q. Moment and luminosity
support must lie within the evolved nodes.

## Matching, intrinsic heavy flavours and reuse

Specify the origin and every target as (Q, nf). At a threshold,
the lower-flavour and higher-flavour values are distinct targets,
including when their Q values coincide. A fixed-flavour EKO card
uses zero and infinite matching scales to select the active range.
Use the EKO matching settings and running coupling consistently
with this convention. [EKO threshold semantics](https://eko.readthedocs.io/en/latest/theory/Matching.html)

Downward evolution within one fixed-flavour region uses the
same solution convention. Downward crossing requires `exact`
or `expanded` in the operator card plus
`apply_operator(..., backward_matching="perturbative")`. This
accepts perturbatively generated heavy input. A declared
intrinsic flavour can remain active throughout a path, as
with fitted charm at the chosen NNPDF4.0 boundary. Downward
crossing through a declared intrinsic direction is rejected.
The exact inverse inverts the truncated matching operator;
the expanded inverse is a truncated series and their difference
can be a higher-order effect. Retain native inactive rows from
EKO in archives for diagnostics. The public observable evaluator
uses the active scheme and does not expose inactive flavours.
A numerical round trip also depends on the grid and discretization.

A cache entry is keyed by both normalized cards and EKO/runtime
versions, with separately recorded archive size and SHA-256.
The successful directory appears atomically only after calculation.
Reopening verifies the actual archive and cards. Use the same
operator across multiple boundary ensembles or different source
members. A change to theory or numerical cards gives a different
operator identity. Preserve the native archive and manifest together.

## Verification routes

The tools in `examples/` prepare pinned Les Houches fixed and
variable-flavour operators, a high-x interpolation refinement,
both declared perturbative inverse variants, and a published
NNPDF evolution example. They compare published reference tables
and check truncated sum rules, not a renormalized PDF. The inputs
and numerical expectations live in the validation JSON files.
[Les Houches reference selection in EKO](https://eko.readthedocs.io/en/latest/development/Benchmarks.html) · [EKO algorithm](https://arxiv.org/abs/2202.02338)

Run `prepare-pdf-evolution.py` and `refine-pdf-evolution.py` with the
validation cards, a writable cache and new JSONL record paths.
Then pass both record paths and the installed ekomark
`LHA.yaml` to `check-pdf-evolution.py`. A fixed PDF member is
queried at target scales only for reference. The published
grid's evolution conventions and numerical differences are part
of the validation evidence. The 2.5.3 release-grid comparison retained a TRN tolerance failure for
charm at (Q=3) GeV and (x=10^{-4}) for all 101 members after grid
refinement. An iterate-exact diagnostic passed for the tested 3 GeV
points under its separate settings. The original TRN result remains
`release_comparison_failed`. EKO 0.15.8 is the tested dependency
for NNPDF 4.1.6. [NNPDF evolution workflow](https://docs.nnpdf.science/tutorials/run-fit.html) · [Native PDF application](https://eko.readthedocs.io/en/latest/overview/tutorials/pdf.html)
