# Global fit checks

Use this guide to review a new ensemble or diagnose a completed fit. Keep
specific release settings in the [worked example](../../examples/nn40-local50/).

## Fix identity before computing

1. Bind each observation to the data revision, dataset and original point ID.
   Record the cut order and units. Verify both covariance axes against it.
   A joint permutation preserves the statistic. A relabelled array with no
   independent identity evidence may be impossible to diagnose numerically.
2. Exercise the actual loading path. A reference central member may load even
   when other files required for ordinary set loading are missing. Record
   the theory, source and build identities, numerical precision and input card.
3. Identify all correlated sources, including ones shared between experiments.
   Sum separate numerators only for blocks known to be independent. If correlations
   cross a proposed boundary, use a joint covariance or state the missing input.
4. Record whether the data are measurements, a training draw or a validation
   subset. Specify which matrix defines the loss and which defines the reported
   goodness of fit. Changing the fitting reference can invalidate training.
   Adding a second evaluation matrix can reuse predictions.

## Preserve the ensemble

Track the candidate, attempt, seeds and export hash together. Check native exit,
monitor status, artifacts and scientific adoption separately. A monitor failure
can coexist with a complete export. A technical retry can preserve the candidate
and seeds. A statistical rejection remains recorded and a replacement gets new
draws. Keep missing CPU cost unknown and count a completed but vetoed training
run once.

Recompute joint selection on each ordered pool. Save the individual veto masks,
thresholds and final mask. Verify publication links and grid hashes against
the native order. Separate metadata changes from changes to the numerical body.
Check central construction, grid axes, scale, flavor conventions and intervals.
For a separate MC central grid, take replica quantiles over the error members only.

## Compare the right quantities

With a fixed matrix C and observations D, let q(T) be the quadratic form
`(T-D)^T C^-1 (T-D) / n`. The native mean of error-member predictions, the same
mean recomputed in another precision, and the convolution of the central PDF
can differ. For double-hadron predictions, averaging need not commute with the
bilinear convolution. Keep uncomputed quantities absent.

The average of q(T_k) minus q(mean(T_k)) equals the average squared distance
of T_k from its mean in the same metric per point. This identity assumes the
same weights, matrix and data. It does not equate a training loss to q.

For a marginal process select the principal submatrix of C before solving.
Weighting these process results by point count is equivalent to setting
cross-process entries of C to zero. Compare against the complete calculation
and retain signed differences. A difference alone does not identify a single
systematic source. A leave-one-member-out check with a fixed pool describes
sensitivity of that estimate. Report interval stability and coverage separately.

## Retain evidence

Create a trusted column receipt when predictions are generated. Bind ordered
point IDs, release identity, member IDs, grid hashes, precision, provider version
and numerical column digests. A later receipt only protects comparisons to
that later state. A column swap can preserve the average. Nearest χ² matching
can assign a wrong candidate. Use the [array interface](../dataset-comparison.md#stored-replica-predictions)
and the native release evidence together.
