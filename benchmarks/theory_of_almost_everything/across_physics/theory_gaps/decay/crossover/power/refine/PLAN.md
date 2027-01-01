# ISCA recovery plan · 1 January 2027

The [previous fresh seeds](../fresh.tsv) are now development examples. In 15 of the 32 strong ISCA site-only trials the mandatory chronological sign test failed. Those same 15 noise draws were reused under both effects, so 30 scenarios were incomplete. All had positive net bits and improved in both later development portions. The test centered very short stretches separately. On the two relevant histories this retains 19.76 of 52.70 units of temperature contrast information. The other five concurrent comparisons retain 71–89%. All existing real results are known.

Exploration on the known cases used the two scripts in this folder, with the original splits in a local cache. Allowing a separate autoregressive coefficient per instrument and taking a broad union of slope intervals lost substantial power. Sorting temperatures and distributing them in alternating order across bins cleared the same sign threshold on the 32 historical seeds and all 32 previously fresh seeds. This reorders dependent observations. It needs a chronological safeguard. I inspected historical p-values for the temporal test and the residual diagnostic before choosing this combination. Treat all recovery on those examples as retrospective.

## Fixed selector before new outcomes

Use only training, screen and confirmation for selection, in the original order on every edge. Keep the original models, splits, signs, likelihood comparison and Kraft costs. Choose the partition from temperatures alone. For each contrast calculate the sum of harmonic information S₀ S₁/(S₀ + S₁) over temporal blocks, divided by that for the three whole splits. If less than half survives and temperature stratification improves information, use the stratified rule. Otherwise retain the chronological rule. No site, serial, seed, outcome or ground truth can choose the partition.

Within each edge of each split use stable ascending temperature-change rank, assigning rows to groups in forward then reverse order repeatedly. Preserve 12, 4 and 4 groups, respectively. For this route require all the following.

- Original replication in both later portions and positive net bits.
- Two-sided exact sign probability at most 2⁻¹⁴ for the disjoint stratified contrasts.
- Chronological two-sided p ≤ 2 to the negative first-round four-candidate Kraft cost (1/320). This is looser than the earlier standalone chronological cutoff. Compare against relaxing that cutoff alone.
- Veto when the sum of six Ljung–Box statistics on within-split, within-assignment fitted residuals has nominal chi-square p < 0.001. Use the sum of lag counts with at most 12 lags or n/4 per series. Treat this as a diagnostic. It does not certify independence. Insufficient variation or support must fail closed.

## Scoreboard

Freeze code before any unseen simulation or revised field run. Replay all 2,112 earlier scenarios. Require exact recovery of the 30 named misses, retain strong successes and compare all adverse changes including partial and weak effects. Repeat with 64 fresh noise seeds per schedule starting at 141000 + 1000 × schedule index, paired across seven conditions. Assess exact, partial, incorrect and unresolved calls separately. Evaluate last-split MSE with unchanged training coefficients. Keep the alias source for site. Report failed cases without tuning on the new seeds.

For each schedule generate 128 new nulls per type with seeds 160000 + 10000 × schedule index + 1000 × type index + replicate. First use the four previous controls in the same order. Then use AR(1) at 0.97 and a mix of edge-specific noise scales and persistence. Preserve order within each deployment and split. Add a stress test with both strong contrasts in persistent AR(1) noise (0.85) for the first 32 AR seeds to measure any cost of abstaining. Count spurious additions to single effects too. No observed increase in false assignments is the empirical target. Check label swaps, test perturbation, support, repeated seeds, partition independence, and conditional null behavior. Replay the three real transfers and three modes, keeping all earlier criteria for unseen deployments unchanged.
