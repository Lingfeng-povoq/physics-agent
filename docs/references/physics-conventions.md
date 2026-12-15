# Physics conventions for PDF research

Apply the sections relevant to the requested quantity. A study's physical and statistical definitions take precedence over the defaults of a convenient example. Concrete settings for existing regressions are in their case profiles and configs.

## PDF quantities and theory

- Distinguish f from xf and Q from Q squared. LHAPDF `xfxQ` uses Q in GeV; `xfxQ2` uses Q squared in GeV squared. Convert explicitly when matching another convention.
- Resolve the hadron/beam, per-hadron or per-nucleon normalization, flavour basis and active flavours. Inspect actual set metadata and valid x/Q domains; do not silently extrapolate or fill an unsupported flavour with zero.
- Record perturbative order, alpha_s, heavy-flavour scheme, masses, evolution settings and scales when relevant. Differences may be research variables; otherwise keep them consistent for a controlled comparison.
- For derived flavour combinations, record coefficients and basis. For moments or sum rules, record the integration range, convergence and treatment of unmeasured tails. A truncated integral need not equal a full-range sum rule.
- For luminosities, record the channel, beam energy, normalization, integration measure and rapidity range. For observables, bind the hard kernel/grid, corrections, fiducial definition and bin integration.
- Positivity checks must apply to the stated scheme, scale and quantity; do not reject arbitrary PDF results solely because a component is negative.

## Ensembles and propagated errors

Read the set's uncertainty representation and confidence level before selecting a formula.

For Monte Carlo PDFs, identify the central definition, actual error members, weights, variance normalization and interval. Exclude a stored central member from the error ensemble when the representation defines it that way. Keep central-member predictions, ensemble averages, standard deviations and quantiles distinct. For nonlinear observables, evaluating a central PDF and averaging member predictions need not commute.

For Hessian PDFs, use the set's symmetric/asymmetric eigenvector prescription and any tolerance or confidence-level conversion. Member count alone does not identify paired eigenvectors or a Monte Carlo ensemble. Use an appropriate verified upstream routine or implement and check the stated method.

Propagate variations through the observable. Distinguish a band divided by a fixed reference centre from an uncertainty on a random ratio. Matching member indices across independently released sets do not establish correlations. Define a joint treatment when the statistic requires one; handle near-zero denominators explicitly.

Keep PDF, alpha_s, missing-order, numerical and other uncertainties identified. Adding them in quadrature or covariance form requires assumptions about dependence. An existing plotting convention does not determine the likelihood.

## Data, covariance and likelihood

Bind the original data version, units, bin identifiers, normalization and selection to the corresponding predictions. Preserve a mapping through cuts and transformations. Transform covariance consistently with a change of units, normalization or basis.

For a Gaussian data comparison, evaluate `chi2 = (t-d).T @ solve(C, t-d)` with the declared C. Specify which experimental, PDF or theory components enter, the treatment of multiplicative systematics, t0 or nuisance shifts, and correlations across datasets.

Plot bars `sqrt(diag(C))` omit correlations. Normalized data or constraints can create dependent modes; handle them through a stated statistical model rather than undocumented regularization. Do not invent unavailable correlations from a figure.

Report chi-squared per retained data point separately from a fitted-model reduced chi-squared. Central chi-squared and its distribution across PDF members answer different questions. A difference between fits' chi-squared values has no automatic Wilks interpretation.

Check whether the comparison data participated in each PDF fit. Correlations or PDF-response plots show sensitivity under the chosen ensemble; establishing the effect of new data may require a reweighting, profiling or refitting study with overlap accounted for.

## Validation and claims

Use meaningful numerical checks, physical limits and target-specific comparisons. A separately invoked native tool sharing the same convolution checks integration; it is not an independent perturbative calculation. A covariance quadratic-form check tests the statistic rather than the hard process.

For fits and updates, retain method, prior, seeds/selection where relevant, and diagnostics. Released-grid predictions, posterior reweighting and a full fit are different delivered results. Follow the declared precision and scope of a reference instead of inferring full-paper reproduction from a similar figure.

## Technical sources

- [NNPDF PDF plots and luminosities](https://docs.nnpdf.science/tutorials/plot_pdfs.html)
- [NNPDF data-theory comparison](https://docs.nnpdf.science/tutorials/datthcomp.html)
- [NNPDF statistics and covariance providers](https://docs.nnpdf.science/modules/validphys/validphys.html)
- [NNPDF data format](https://docs.nnpdf.science/data/commondata.html)
- [NNPDF fitting methodology](https://docs.nnpdf.science/n3fit/methodology.html)
- [LHAPDF interface design](https://www.lhapdf.org/design.html)
- [LHAPDF metadata](https://www.lhapdf.org/config.html)

Use the installed implementation and pinned version to resolve differences from a current web example.
