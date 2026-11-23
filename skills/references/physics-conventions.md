# PDF physics conventions

Read the section relevant to the current decision. The task and installed backend define the implemented calculation; use the references below to understand and extend it.

## PDF values

- The current PDF comparison outputs `x*f_i(x,Q)`. LHAPDF `xfxQ` accepts Q in GeV; `xfxQ2` accepts Q squared in GeV squared. Record the quantity and scale, and convert explicitly if a paper plots `f`.
- The local flavour interface accepts PDG IDs: 1=d, 2=u, 3=s, 4=c, 5=b, 21=g and negative quark IDs for antiquarks. Check the set's actual flavour list and x/Q domain.
- Fix the hadron species, perturbative order, alpha_s and relevant theory assumptions for a controlled comparison. If their difference is the research variable, state it.
- Compare at a common grid and scale. A released PDF can be evaluated only within its supported capabilities; a filename alone does not establish the evolution scheme or fitting history.
- `pdf_compare` normalizes to the first set's member-0 curve. A normalized band uses that fixed denominator. It is not an uncertainty for a random ratio of two ensembles.
- Near-zero denominators need a defined mask or an absolute comparison. Inspect the CSV when fixed plot limits hide values.

## Ensemble statistics

The verified project tasks use Monte Carlo replicas. Read set metadata before extending to another representation.

For N error members, define the replica mean and population spread by

```text
replica_mean = sum(t[r], r=1..N) / N
replica_sigma^2 = sum((t[r] - replica_mean)^2, r=1..N) / N
central_prediction = t[0]
```

The current tasks preserve validphys's `ddof=0` spread. Exclude member 0 from that spread. Do not replace the declared centre by the compressed replica mean. For hadronic predictions, evaluation with a central PDF and averaging replica predictions need not coincide.

A central 68% quantile interval and a one-standard-deviation band are different summaries; the current PDF plotting backend records the validphys 15.87/84.13 percentiles separately. Label both if shown. Hessian eigenvectors and confidence-level rescaling require their own prescription and a supported backend.

Replica indices from independently released PDF sets do not define paired draws. A central ratio is supported; a ratio uncertainty requires an explicit joint treatment. Keep PDF, alpha_s and missing-order uncertainties separately identified.

## Data and theory

Resolve dataset identifier, variant, original bin indices, cuts, observable units, normalization, theory ID and correction factors. Read the theory card for alpha_s, masses, perturbative order and scale choices when compatibility is in question.

For the frozen W+jet study: the task specifies `ATLAS_WJ_8TEV_WP-PT`, `legacy`, theory 200 and the QCD correction, with all 16 bins. The adapter's explicit all-point mask implements the requested `nocuts` policy. An empty/default filter is not a reliable replacement.

The multi-PDF W+jet extension keeps that same data/theory setup, member 0 and 100 replicas for each set, unshifted predictions, and experimental covariance. Confirm availability and exact validation constraints in the local extension.

Use the same ordered data vector and covariance across a controlled PDF comparison. Diagonal plot bars are `sqrt(diag(C_exp))`; preserve off-diagonal correlations in chi-squared. Correct units consistently for data, predictions and covariance.

Whether the data entered a PDF fit is a separate factual question. Establish the fit's data version and cuts from its paper or configuration. Do not infer participation from a set's name or from how well it describes the measurement.

## Correlated comparisons

For residual `r = t - d`, evaluate `chi2 = r.T @ solve(C, r)` using the declared covariance. Preserve the backend's checks on ordering, finite values and positive definiteness. The present task prescription uses experimental covariance with `use_t0=false` and adds neither PDF nor theory covariance.

Changing the covariance, nuisance-shift convention or cuts changes the statistical problem. Carry such a request into a separately specified analysis with appropriate implementation. Do not tune these choices to improve a frozen reference match.

Central chi-squared and the distribution of replica chi-squared answer different questions. Report `chi2/N_data` with the retained point count. It is not automatically a fitted-model reduced chi-squared with `N_data - N_parameters` degrees of freedom.

A per-bin difference divided by its diagonal experimental error is a descriptive scale, not the correlated global discrepancy. A difference between PDF-set chi-squared values does not automatically yield a Wilks significance or establish a globally superior fit.

An independently recomputed covariance quadratic form checks the statistic. A separate validphys invocation checks integration and outputs. If both paths share the same upstream convolution, neither constitutes an independent perturbative calculation.

## Official technical references

- [NNPDF PDF plots, distances and luminosities](https://docs.nnpdf.science/tutorials/plot_pdfs.html)
- [NNPDF data-theory comparison](https://docs.nnpdf.science/tutorials/datthcomp.html)
- [validphys statistical objects and providers](https://docs.nnpdf.science/modules/validphys/validphys.html)
- [NNPDF experimental data format](https://docs.nnpdf.science/data/commondata.html)
- [LHAPDF interface design](https://www.lhapdf.org/design.html)
- [LHAPDF metadata flags](https://www.lhapdf.org/config.html)

The task's version pins and saved implementation provenance take priority over unverified assumptions about a newer web example.
