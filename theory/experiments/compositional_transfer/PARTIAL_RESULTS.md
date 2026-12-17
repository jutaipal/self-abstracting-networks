# Partial revision: fresh-seed follow-up

Predeclared PARTIAL_PROTOCOL.md at 9d63394, source 3e6b561,
executed exact function in four six-seed batches. CLI not independently
rerun. 24 fresh seeds, three scenarios, seven sample sizes, 504 paired
rows. All methods see identical source and target observations within
a seed. Same rank, graph prior, target fitting and error threshold as
initial experiment. Partial revision selects k old-span directions
and 4-k complementary directions, or unrestricted PCA, by source
leave-one-edge-out error. Each option refit without left edge.
Continuous conventional comparator chooses top eigenspace of
C+gamma P_old by the same source CV, including old and new endpoints.
The old span is itself estimated, not true. Both methods optionally
retain the same private shrinkage variance .025. More source fitting
cost than frozen or binary choice; no matched training compute.

Changed-rule condition, 24 paired fresh seeds, mean excess risk:

| Model | 0 examples | 4 | 16 | 64 | 128 |
|---|---:|---:|---:|---:|---:|
| Frozen |3.32846|3.28644|3.18349|2.88194|2.80997|
| Unrestricted PCA |2.29473|1.89837|1.41305|1.21104|1.14350|
| Binary old/new |2.29367|1.98372|1.56204|1.34905|1.27166|
| Regularized PCA |1.74987|1.51378|1.25317|1.04511|.98682|
| Partial revision |1.45471|1.26128|1.00220|.79093|.75187|
| Regularized PCA + private |1.74987|1.47688|1.01212|.41806|.21203|
| Partial + private |1.45471|1.24844|.81877|.34938|.17742|
| Full graph covariance |2.30752|1.88224|1.11637|.41249|.20182|
| Target-only ridge |5.25538|4.45292|2.70856|.57893|.23880|
| Oracle span |.71309|.46956|.21228|.07013|.02949|

Partial revision selects k=2 in 17/24 revised seeds, k=3 in 6,
k=4 in 1. Stable: k=4 in all 24. At zero target examples partial
risk is 56.3% below frozen, 36.6% below unrestricted PCA and
16.9% below continuous shrinkage PCA. At 16 target examples
partial+private .81877 vs regularized+private 1.01212 (19.1%
lower), full graph covariance 1.11637 (26.7% lower). All three
reach threshold .5 at 64, so no sample-count improvement over
these strong transfer controls at the predeclared threshold.
Target-only reaches threshold at 128. Without private residuals
the fixed learned spans never reach .5. Stable old/partial/shrink
reach at 16, target-only at 128. Private (energy 4): target-only,
graph covariance, partial hybrid and shrinkage hybrid all reach
at 128; target-only best of these at 128 (.23899 vs .47767
partial hybrid). Partial hybrid is slightly worse than shrinkage
hybrid at 16 in private condition (3.612 vs 3.580). Strong
new independent effects still require substantial adaptation.
No general claim based on favourable pointwise risk or thresholds.

Mathematical interpretation: for fixed old subspace P, if we
restrict new rank-r space to direct sum of k dimensions in P and
r-k in P_perp, maximizing captured covariance trace decomposes
into two independent Ky Fan eigenvalue problems. For any symmetric
positive-semidefinite C, block cross terms make no contribution to
trace on such a direct sum. Select leading k eigenvectors of PCP
restricted to P and leading r-k of (I-P)C(I-P) restricted to P_perp.
This is exact within the restricted class, not necessarily the
best unconstrained rotation. If true structure retains a subset
of old directions and adds orthogonal new ones this class contains
the truth; otherwise it can exclude it. Independent validation
chooses among candidate k and unrestricted PCA. Standard constrained
PCA and covariance shrinkage can exploit the same principle.
The experiment supplies exactly the favourable partial-retention
structure; no claim of novelty or robust advantage on rotated,
nonlinear, or biological tasks. Test those next, with independent
confirmation and actual representation complexity.
