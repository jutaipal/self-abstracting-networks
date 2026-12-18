# Unknown multi-parent hierarchy: numerical checks

Source simulate.js and raw results.json, exact committed experiment function
executed in the tool runtime on eight seeds 56101–56108; standalone Node
wrapper not separately executed. Each seed has two contexts and three
dictionary regimes, 48 datasets. This is a numerical check of a deliberately
constructed model, not a raw-sequence or competitive neural benchmark.

Ambient d=48, 9 latent signed unit vectors, support 16, *all* supports
identical within a seed but sign patterns differ. Two supplied noisy anchor
vectors, five independently noisy observed operators of arities 1,2,1,1,1.
Unknown rule labels, order and depth. Signal amplitude 5b per active output
coordinate, b from the union-bound formula. Each context has seven reachable
rules and seven/eight reachable vertices. There is a two-parent composition,
an alternative derivation and cycle. Context 1 redirects one two-parent rule
to a previously inaccessible branch, retracts one old vertex, preserves
the unaffected route to the common downstream vertex. All operators are
materialized as dense Gaussian arrays. Queries use only decoded vectors;
truth is used for evaluation and calculating the maximum interference.

| Regime | Exact reachable rules and vertices /16 | Max cross-talk/b | Max absolute cosine | Mean false rules |
|---|---:|---:|---:|---:|
| Identical supports, orthogonal signs |16|0|0|0|
| Identical supports, mildly nonorthogonal |16|1.25|.125|0|
| Near duplicate |8|5|.875|1|

All 48 runs recover all and only reachable vertices, but near-duplicate
context 1 creates two extra false rules per run; context 0 is exact.
No missed true rules in these runs. The mildly nonorthogonal case exceeds
the conservative b cross-talk condition, so its success is empirical only.
The near-duplicate control shows why correct primitive recovery is not
sufficient for correct inference of their relationships. Average queries
86.5; no inference-time or compute advantage claim.

## Independent confirmation stress test

dual_confirmation.js generates independent Gaussian operators, conditional
on the archived exact recovered banks (all 48 happened to be exact, so
the simulator reconstructs the vectors from their latent IDs). This is
a diagnostic of confirmation conditional on exact discovery, not an
end-to-end correction pipeline. Compare ordinary matched contraction
with dual bank V=U(U^T U)^-1. Matched threshold 2b; dual threshold b times
the product of dual-vector norms (no extra margin for unknown-parent
cross-talk). This difference is intentional but makes it inappropriate
to attribute the entire performance gap to the query geometry alone.

| Regime | Matched exact /16 | Dual exact /16 | Matched false rules | Dual false rules |
|---|---:|---:|---:|---:|
| Orthogonal |16|16|0|0|
| Mild overlap |16|12|0|4|
| Near duplicate |8|8|16|25|

Neither method misses true rules in this check. Maximum projected SD
inflation for dual tensor queries 7.1111 in near-duplicate condition.
Dual confirmation is NOT a solution by itself. Known-parent cross-talk
cancels algebraically; unknown-parent cross-talk does not. The test
threshold accounts for Gaussian noise, not unknown interference. It
would be invalid to claim calibrated false rule control from this
threshold when the bank is incomplete. Preserve negative results.

The next step is shared-versus-contrast decomposition and testing whether
the difference between similar representations has independent statistical
support, rather than automatically inverting an ill-conditioned bank.
See theory/ENDOGENOUS_HIERARCHY.md. No new mathematical priority claim.
