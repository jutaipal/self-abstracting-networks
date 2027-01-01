# Follow-up after fe0580f1

The eight-group release check never promoted anything. The paired point
estimate matched the stricter check under a shift. Run new seeds 79001–79016,
keeping the original results. Two questions remain.

1. Does a fixed analytic bound on paired improvement improve release sensitivity
   at the same audit cost? Use the reverse triangle inequality on the fixed
   regressors in replay.py, with unit bound as the comparison. Re-run the
   four deployment cases on fresh seeds, preserving the point baseline.
2. The shifted pilot created one relapse, without repeated fluctuations.
   Start within tolerance. Supply twelve successive Tier 0 proposals, improving
   in confirmation but alternating on a different deployment population.
   Use 64 fresh paired groups each. Compare immediate, point, unit-bound,
   pair-bound and frozen policies. Compute the exact population loss under
   uniform noise. Include a mid-run change of optimum as a falsifier of
   "just freeze". Expect a sensitivity versus false-change tradeoff.

Use the same 14 days for each policy. This follow-up tests two selected
mechanisms, with no inference about the prevalence of either.
