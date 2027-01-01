# Independent training replicas · separate exploratory check

The primary test estimated scatter over cases for a single graph.
Use fresh paired seeds 73201–73208 for the masked and label-shuffled
worlds. For each round, train eight ordinary graphs with independent
initialisations on non-overlapping shards of all data available before
that round, using the phase schedule of the ordinary comparator. The
same replica bank serves both noise estimates. Project each replica's
residuals on its own disjoint shard of the new evidence batch. Estimate
the covariance of the mean of these eight vectors with 20% shrinkage
toward isotropy, or impose a spherical covariance. Contrast against no
gate and ordinary training. Subtract a threshold from all 256 block
sign flips. Permutations are descriptive screens. Eight shards leave
considerable covariance uncertainty and do not justify an exact test.
The extra fits are accounted for separately, never deployed.
