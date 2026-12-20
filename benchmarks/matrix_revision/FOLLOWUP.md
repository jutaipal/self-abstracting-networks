# Can the graph propose a useful addition?

The pilot used a favourable candidate bank. Conditional and ordinary
screening produced identical test errors. In the stress case, separation
alone prevented crossing yet worsened prediction. This motivates a new
comparison on seeds 601–610. The generator stays the same. The fitting
algorithm receives only X, Y and three anchor directions. No proposed
direction is supplied. The hypotheses were developed after the first pilot.

Fit the three features. For each of the first two left singular vectors u
of the residual matrix, form the symmetric matrix Zᵀ diag(u) Z, using
whitened training inputs Z. Take its eigenvector of greatest absolute
eigenvalue. This maximises the absolute association of squared
projection with u. Look at both signs and also each existing feature
plus half of each signed direction. The two vectors yield 16 candidates.

Compare against two random unit vectors with exactly the same construction,
head fitting, screening, trial budget and acceptance rule. The random
control also gets the learned parents. Compare an unrestricted update
and a fixed-angle constraint with the neighbour-dependent constraint.
Repeat with ordinary residual screening. The pilot stress case is primary.
Report prediction and weak skill together. Check the aligned missing case,
no missing feature, badly wrong prior and independently permuted labels.
The number of extra computations for spectral discovery is not matched.

A random direction can be adequate if joint fitting can rotate the new
channel. A tie would weaken the case for spectral proposals. This is a
small exploratory replication within a known simulation family.
