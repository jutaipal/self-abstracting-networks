# Can the network avoid learning the wrong alignment?

27 December 2026. **The most reproducible prevention effect came from giving cross-context observations equal weight early.** Sparse two-way communication is worth testing further. Broadcasting messages across all contexts made performance worse than leaving the two predictors independent. This is a shallow, synthetic test of communication during learning. It does not demonstrate formation of a hierarchy of abstractions in a deep network.

## Fresh comparison with the same final training objective

After the first screen, we changed the protocol to isolate lasting effects. All messages stop at step 1000 and every predictor receives the same 4:1 local weighting for 778 more steps. Each number below is mean step-1778 test RMSE on unseen cross-context pairs. The first two rows read a fixed single predictor. The remaining rows use the same independent confirmation rule to select one of two predictors.

| Before release | Two factors, 24 seeds | Four factors, 16 seeds | Scrambled, 8 paired controls |
|---|---:|---:|---:|
| Local weighting throughout | .888 | 1.293 | 1.903 |
| Equal weighting first | .280 | .938 | 1.852 |
| Independent pair | .280 | .925 | 1.900 |
| Sparse lower → upper | .279 | .925 | 1.897 |
| Sparse upper → lower | .280 | .905 | 1.859 |
| Sparse two-way at triangle | **.259** | **.878** | 1.867 |
| Two-way at random site | .283 | .947 | 1.876 |
| Two-way everywhere | .349 | 1.019 | 1.909 |
| Random direction at triangle | .280 | .941 | 1.877 |

1. The equal-weight start reduced RMSE by .608 (paired 95% interval .424–.779) and .356 (.191–.537) respectively. Absolute errors above 1.6 fell from 6.29% to 0.12% and 15.37% to 7.84%. The schedule uses the same number of parameters and updates as the original single path. A plausible explanation is that strong local observations establish incompatible frames before enough evidence passes between contexts. The design deliberately gives those local examples four times the original weight of cross-context examples. Applications with different sampling or noise could behave differently.
2. The extra advantage of targeted two-way messages over the independent pair was uncertain. The two-factor change of −.021 was almost entirely due to seed 89503 (.770 → .262). No other seed changed by more than .0001 in absolute RMSE. The four-factor change was −.047 (−.154 to +.045). On four factors it beat sparse upward-only messages by .047, but the interval against downward-only included zero. Structured corruption left all methods with large errors. Small improvements on that control further limit a motif-specific interpretation.
3. The next test should retain the equal-weight start as the single-path baseline. For genuine hierarchical wiring, connect local and shared representations through a learned alignment and use separate confirmation to decide when each direction contributes. Compare against direct factor mixing and a random gate at identical times. The present two-way result is too weak to justify mandatory message passing.

## First screen and negative findings

The initial screen kept both training objectives in place throughout. Mean cross-context RMSE at 1778 with the same confirmation-selected readout for each pair follows.

| Wiring | Two factors | Four factors |
|---|---:|---:|
| Independent | .378 | .805 |
| Up everywhere | .698 | 1.285 |
| Down everywhere | .484 | .811 |
| Both everywhere | .685 | .959 |
| Alternating flow wave | .641 | 1.188 |
| Randomly dropped connections | .555 | .925 |
| Insert upper path at 316 | .562 | 1.247 |
| Two-way at triangle | .338 | .843 |
| Two-way at random site | .350 | .800 |
| Two-way at largest residual on matched visits | .398 | .909 |

A fixed balanced head scored .492 and .813 versus .903 and 1.306 for the original local emphasis. At step 562 its mean number of directed edges above the error threshold was 1.08 vs 18.25 on two factors and .05 vs 9.10 on four. These counts use training errors and cannot certify generalisation. The single-head balanced warm-up through 316 scored .414 and .849 at 1778. In the paired scrambled control, the always-balanced path was worse than local weighting (2.018 vs 1.887). The triangle rule fired on 2,059 of 2,124 scrambled visits. High error is not sufficient evidence of a fixable state.

## Pattern library

[Pattern catalogue](flow/patterns.tsv) · [Root counts and interventions](flow/hosts.tsv) · [Weighted graphs](flow/graphs.tsv) · [Extraction](flow_patterns.py)

Rebuilt the exact step-562 graphs on all 104 [SCALE8](SCALE8.md) cases (80 independent worlds and 24 paired corruptions). Each row of the graph file is one source context. Entries are training MSE to each destination. Self edges are omitted and stored as zeros. High means RMSE above .8. For a triangle rooted at context 2, read the bits in order 0→1, 0→2, 1→0, 1→2, 2→0, 2→1. The two other vertices are exchangeable. Pinned autoseed_graph canonicalisation maps 64 labelled encodings to 36 distinct rooted patterns. Archive all of them including zeros. The host table preserves every seed, root and count along with the original validation and test effects. No simulator truth enters the graph.

| Pattern | High errors relative to root | Two-factor worlds | Relative test benefit | Four-factor worlds | Relative test benefit |
|---|---|---:|---:|---:|---:|
| 000011 | Outgoing to both neighbours | 20/48 | .139 | 21/32 | .010 |
| 000111 | Outgoing to both and incoming from one | 35/48 | .157 | 8/32 | .029 |
| 010111 | Both directions to both neighbours | 38/48 | .157 | 3/32 | −.0002 |

Here both neighbours have low error with one another. Benefit is the root's decrease in test cross RMSE after a coordinated rotation relative to the mean decrease over all eight possible sites, weighted by occurrences within a world and averaged across worlds with that pattern. Validation uses the analogous MSE difference 100 steps after the intervention. These are descriptive associations with the measured effects of moving a site. Overlapping motifs do not establish a causal role for the individual edges. On the corrupted control, 010111 still occurred in 23/24 worlds but the average relative benefit was only .0009.

Slow denotes at most 5% training loss reduction from steps 316 to 562. The two-factor cohort contained 19 slow worlds with confirmation MSE above .8 and five slow worlds below or equal. Average occurrences of 010111 per root were 1.16 and .55. None of the four-factor worlds met this progress criterion. There were no slow low-error scrambled worlds. Missing comparisons are marked NA. We chose 010111 as a symmetric test case on these historical data and tested it on new seeds. Its low prevalence in the harder case limits its usefulness as a general detector.

## Wiring and controls

[Native exchange](native_flow.py) starts two parallel predictors from identical factors. The lower path uses the existing 4:1 weighting of within-context to cross-context examples. The upper path gives all training examples equal weight. Both have unit total weight per row. This increases the fraction assigned to cross-context links from 7/31 to 7/13. Both fit the same examples, with the same step size .09, ridge .012, rank and initial coordinates. They represent two levels of evidence pooling in a shallow model. There is no learned deep hierarchy here. A pair costs twice the factor storage of a single predictor. No speedup claim.

Every ten updates send a fraction of the difference in corresponding factor coordinates from one path to the other. Apply to both sides of the bilinear predictor simultaneously. For lower and upper vectors L and U, the new vectors are L + d(U−L) and U + u(L−U). The difference contracts by 1−u−d. With u = d = .15 everywhere the difference shrinks by 30% per exchange before subsequent training updates. Symmetric mixing conserves the mean factor, but not predictions. Arbitrary rotations of the latent coordinates make raw factor averaging risky. These are hypotheses for the observed behaviour.

- One direction uses .15 in that direction, zero in the reverse. Full exchange uses .15 each way. The wave varies each coefficient between 0 and .30 in opposite phase over 200 steps. Drop independently masks each direction and context with probability .5 and doubles retained coefficients. Insert duplicates the original path at step 316 and then balances the second path. The warm control alone trains a single balanced path through step 316 before switching to the original weights.
- Sparse two-way exchange selects one root maximising the count of 010111 in its lower predictor. Abstain when absent. Random and residual routes fire at those same times, with random or highest incident-error targets. The residual control uses its own lower prediction to rank sites. This is a native message during training, distinct from the analytical rotation used to measure historical intervention effects.
- [Screen](flow/means.tsv) uses 89101–89124 with two factors, 89201–89220 with four and the first 12 two-factor seeds scrambled. Read steps 316, 562, 1000 and 1778. Stars in raw files mark the head with lower confirmation MSE at each read, with no feedback into training. Report fixed heads too, since selection has its own value. [Paired contrasts](flow/contrasts.tsv) use 10,000 seed bootstrap resamples (89400). [Tests](flow/check.log) verify directional isolation, message algebra, gate counting, readout logic and independent baseline replay.
- [Fresh release test](flow_release.py) uses two-factor seeds 89501–89524, four-factor seeds 89601–89616 and eight paired scrambled controls. The separate lower predictor supplies identical trigger times and roots to all sparse directional variants. Shake sends .30 in one randomly chosen direction at each event. Full broadcast continues at every tenth step. After step 1000, disconnect all paths and train both on the original 4:1 objective for 778 steps. In the [summary](flow/release_summary.tsv), readouts 0, 1 and 2 mean fixed lower, fixed upper and confirmation-selected head respectively. [Per-world scores](flow/release.tsv) and [routes](flow/release_routes.tsv) preserve decisions. Paired bootstrap seed 89701. All intervals are descriptive without multiplicity correction. Both runners require exact first-seed replay with test labels masked for every condition.

Use the dependencies in [SCALE8](SCALE8.md), including the pinned canonicaliser. From this directory, three CPU workers suffice.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nohup bash -ec 'python flow_patterns.py && python native_flow.py && python native_summary.py && python flow_release.py' > native-replay.log 2>&1 &
```
