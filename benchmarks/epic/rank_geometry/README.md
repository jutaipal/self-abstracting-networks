# When can one score serve both EPIC objectives?

This note extends the earlier continuous ranking argument to a **finite**
list with ties in observed positive counts. No EPIC measurements were
accessed or redistributed. No submission. See the
[metrics](https://epic.autosome.org/docs/performance-evaluation-metrics),
[scorer](https://github.com/autosome-ru/EPIC_scoring) and
[data conditions](https://epic.autosome.org/docs/data-usage-agreement).

## A common ordering theorem

Fix the inputs. Suppose counts at different positions are conditionally
independent and there is a scalar s such that, as s increases,

1. the probability of a positive count is nondecreasing, and
2. the distribution of the count given it is positive is increasing
   in monotone likelihood ratio order.

For the second condition, write q_i for each positive-count probability
mass function. For s_i >= s_j and u > v > 0 require

    q_i(u) q_j(v) >= q_i(v) q_j(u).

Then ranking by decreasing s simultaneously maximizes expected average
precision and expected positive-only dense-rank correlation **among
strict score orderings**. Resolve equal s by any fixed ordering. Use
zero for the correlation of degenerate lists. No assumptions on the
distribution of inputs are needed. Independent Poisson observations
ordered by their means meet both conditions, since the ratio of the
conditional masses is proportional to the ratio of means raised to the
observed count (for positive means).

**Proof.** Take an adjacent inversion, and condition on all other counts.
For AP a swap only matters when exactly one count is positive. With h
positives above ranks k and k+1, and M positives in this case, the
benefit of the positive appearing first is (h+1)/(M k(k+1)). The
probability difference between the two possible single positives is
p_i-p_j, which is nonnegative.

For dense-rank correlation, if fewer than two of the swapped positions
are positive, the order of positive items is unchanged. Otherwise,
condition further on the unordered multiset of their two counts. The
positive list length, both rank means and both denominators are fixed.
The two positive positions are adjacent. The difference in the
correlation numerator from assigning the higher observed value to the
higher score equals the difference of their dense outcome ranks.
This is nonnegative, including ties. The probability difference of the
two assignments is nonnegative by condition 2. Summing the adjacent
improvements proves the assertion. The proof does not cover choosing
which predictions to tie, spatial dependence, or arbitrary zero inflation.

## Counterexample and computation

With four observations taking values 0 through 3, rank_check.py sums
over all 256 outcomes for all 24 orders. For a log-linear probability
family both metrics prefer increasing s (expected AP .9544, correlation
.4092). Reverse only the positive-count distributions across positions.
The AP-optimal order now yields correlation -.4399 and the reverse yields
+.4399. Thus a good occurrence predictor can be a bad strength predictor.
The calculation is exhaustive using floating point, not machine proof.

## A practical test before combining scores

Reserve disjoint contigs within the permitted training subset. Train
baseline, presence and conditional magnitude predictors on other
contigs. Use only challenge-permitted inputs. Supply one NPZ file of
equal-length, finite, numeric arrays count, reference, presence, amount,
contig and split. The split array is 0 for validation and 1 for held-out.
Scores must increase with predicted response. No genomic records are
included. Use a separately reserved region if the grid is redesigned.

    python rank_check.py
    python check_scorer.py /path/to/EPIC_scoring
    python offline.py predictions.npz

The harness compares 21 mixtures of within-split midrank scores,
minimizing maximum validation shortfall relative to the observed range
of each metric. On held-out data it recomputes the marginal ranks
without labels and evaluates once with dense ranks. This compromise
is a diagnostic heuristic. It does not optimize leaderboard rank.
The score checks use the official Python classes, zero noise threshold,
and synthetic count labels (scorer.py blob 9edfb53c0721dd359cc575d3ea11dd9de45ff22d).
All eight paired calculations agree within 1e-12. In the aligned
synthetic example the compromise improves AP from .3512 to .3567
but lowers correlation from .6253 to .5824 compared with the toy
reference. It cannot be claimed to improve EPIC performance.

The test most worth doing on measured data is whether positive
probability and positive-count strength are ordered consistently across
held-out contigs and replicates. If so, share a score. If they diverge,
preserve separate estimates until the final validation tradeoff.
