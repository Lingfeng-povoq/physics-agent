# Methods for determining or updating PDFs

Read only the branch selected for the study. These are method and integration instructions, not a claim that this repository has already executed every branch. Use native NNPDF capabilities where suitable; develop missing interfaces as part of the authorized research work.

## Refit with NNPDF

The fit runcard specifies data, theory and fitting choices. Resolve basis/parametrization, preprocessing, applicable sum rules/positivity/integrability conditions, pseudodata, train/validation strategy, seeds, optimizer, stopping and selection. Preserve the selected methodology; do not inherit another study's settings without justification.

For the installed release, check the official [fit tutorial](https://docs.nnpdf.science/tutorials/run-fit.html) and local command help. The documented sequence is:

```text
vp-setupfit <runcard>.yml
n3fit <runcard>.yml <replica>
evolven3fit evolve <fit-directory>
postfit <desired-replica-count> <fit-directory>
```

Prepare resources before training, evolve the fitted PDFs and apply the declared postselection. Bind replica identities and actual accepted/rejected counts to the final grid. A changed runcard requires refreshing affected prepared resources; do not bypass upstream consistency checks to continue.

Separate data-generation, training/validation and initialization seeds. Inspect convergence, validation behaviour and imposed constraints. Use [closure tests](https://docs.nnpdf.science/tutorials/closuretest.html), stability studies or independent predictions when they address the intended claim. Do not add optional hyperparameter scans to an unrelated prediction task.

References: [methodology](https://docs.nnpdf.science/n3fit/methodology.html), [runcard fields](https://docs.nnpdf.science/n3fit/runcard_detailed.html), [fitting tools](https://docs.nnpdf.science/n3fit/index.html).

## Reweight a Monte Carlo prior

Define the new information, covariance, likelihood prescription and prior ensemble. Check prior data inclusion and cross-correlations before combining information. Calculate predictions for the actual prior replicas.

NNPDF supplies [reweighting providers](https://docs.nnpdf.science/_modules/validphys/reweighting.html), including weights, effective replica count and unweighting. Inspect the installed provider signature and chosen likelihood: the NNPDF weight expression includes a chi-squared-dependent prefactor, so replacing it by a bare exponential changes the prescription.

Save normalized weights, member correspondence and the defined effective ensemble size. Examine concentration and stability before interpreting a posterior. If the prior poorly covers the posterior, additional prior samples or a refit may be necessary. Resampling the surviving weight distribution cannot create new information.

Compare the resulting distributions and requested observables with the prior. Do not describe the update as a retraining of the original fit.

## Profile a Hessian representation

Specify eigenvector coordinates, confidence/tolerance convention, data likelihood, nuisance treatment and the order of the PDF/observable response approximation. For fixed covariance and a declared quadratic prior, use [the linear profiling tool](../../docs/pdf-profiling.md) after checking those assumptions.

If needed, implement the objective and verify it on an analytically controlled quadratic case before using the study data. Check pulls, curvature and departures from the local response approximation. If the approximation fails, revisit the method instead of presenting a local profile as a general refit.

Record the reference for the selected profiling prescription and its limits. This outline does not prescribe a universal tolerance, uncertainty formula or profiling executable.
