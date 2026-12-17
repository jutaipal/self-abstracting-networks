# Same-evidence comparison: conditional partial revision versus continuous shrinkage

Predeclared SAME_EVIDENCE_PROTOCOL.md at 0c3590c, source 3215d4c.
Eight fresh seeds 26501–26508, same generator, source data splits,
final coefficient fitting, held-out combinations and target adaptation
as conditional factorial. Exact committed function executed in two
four-seed batches; standalone Node wrapper not independently rerun.
32 scenario-seed records, 160 target-prefix records. All per-seed
records retained. This is a small descriptive replication, not a
confirmatory significance test.

Both partial and continuous PCA regularization receive identical
jointly fitted D pair coefficients and the same fitted-model validation
on C. Both allow the old span and use the same rank and pair prior
trace; seven continuous vs six partial candidate banks. Continuous
regularization is top rank-four of C_joint+gamma P_old with a fixed
predeclared gamma grid. Partial reconstruction is top k old-span
directions plus top 4-k complementary directions (or unrestricted PCA).
No target labels used for source selection. Soft versions retain equal
prior variance outside and inside the learned rank-four span.

| Method | Additive | Stable | Changed | Private |
|---|---:|---:|---:|---:|
| Frozen hard | .93127 | 1.37753 | 3.93457 | 4.38082 |
| Original partial | 1.06860 | 1.42212 | 3.53758 | 3.95990 |
| Full joint isotropic | 1.55115 | 3.08660 | 2.98645 | 3.46403 |
| Full joint empirical covariance | 1.88793 | 3.29514 | 3.22477 | 3.66595 |
| Same-evidence continuous hard | .93127 | 1.39228 | 3.01703 | 3.47764 |
| Conditional partial hard | .93127 | 1.37753 | 2.07533 | 2.53806 |
| Same-evidence continuous soft | 1.08849 | 1.58083 | 2.52770 | 2.99500 |
| Conditional partial soft | 1.08849 | 1.57396 | 1.95634 | 2.41733 |
| Oracle support/span | .24175 | .44564 | .45770 | .92449 |

Mean excess squared prediction risk over 35 held-out contexts. Changed:
hard partial is 31.2% below same-evidence hard continuous; soft partial
22.6% below same-evidence soft continuous. Each has 6 wins, 1 numerical
tie (absolute tolerance 1e-7), 1 loss against its continuous counterpart.
Both beat full joint isotropic in 8/8 changed seeds. Combined with
the earlier factorial, this supports conditional proposal evidence and
selective retention of old knowledge in this favourable model; do not
pool the two stages as a single preregistered test of the same-evidence
control. Under stable structure, hard partial retains the frozen score,
soft residuals increase risk, and differences versus continuous
shrinkage are small and inconsistent. Additive-only remains best in
the additive truth. At 16 target observations in changed truth:
partial hard 1.21646, soft 1.18549, continuous hard 1.69765,
soft 1.45603, full isotropic 1.58945. All cross predeclared error 1
at 64 on the sample grid; no demonstrated reduction in sample count.
In the private condition at 16 examples hard partial is better than
soft partial (2.91928 vs 3.01118), so soft retention is not always
preferable. Source data for changed/private identical; private triple
direction is unidentifiable; those are not independent replications.

## Limits and path forward

The selected model has a supplied degree-two interaction language,
known old-feature rank, a partly retained exactly orthogonal latent
span, idealized source coefficient observations and Gaussian noise.
The method remains a constrained PCA/empirical Bayes construction.
The continuous comparator's fixed gamma grid is not optimized across
all regularizers. No matched total training compute, actual sparse
execution, raw-sequence motif discovery, or independent certification
of accepted endpoint risk. C is held out from fitting each candidate,
but used to choose among candidates; it is not an independent final
test of the selected model. F pair tests are independent of D/C bank
selection, but final fits pool D/C/F. Target vertices and labels are
held out. Soft methods are full-dimensional, not sparse execution.

Next decisive experiment: repeat conditional evidence and reversible
proposal selection on raw sequence/context responses with unknown
overlapping motifs, changed PWM affinities, and TF-gated pair
interactions. Compare against an otherwise identical recursive
feature-first pipeline with revision disabled, and conventional
joint interaction fitting with same evidence and private shrinkage.
Include rotated rather than exactly orthogonal changes, negative
transfer, independent confirmation of graph edits and count true
executed arithmetic. Use a prespecified smaller target sample grid
or learning-curve integral as a supplementary metric, not retroactive
change of the present threshold. Preserve unresolved private residuals
rather than treating nonsignificance as evidence of absence.
