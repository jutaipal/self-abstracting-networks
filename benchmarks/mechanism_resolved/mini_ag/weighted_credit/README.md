# Overweighting where the feature is: gradient emphasis along a feature's path (MR001)

23 Dec 2026. Question: the MR001 diagnostics showed that a conventional network fails on rare motifs because the
per-sequence signal is too weak to be separated from spurious 7-mers by SGD (not capacity, not label noise). Can the
gradient be **emphasised only along the paths leading from a feature's location**, rather than per read or for the whole
graph, and does that help a network that is otherwise unchanged and trained end to end?

Setup (all scripts reuse `../run.py` and `../learning_curve/lc.py` unmodified): MR001, n = 6000, MiniAG (the branch's
convolution/attention network), 30-epoch cap, early stopping on unweighted validation MSE, metrics from `lc.metrics`.
Weights use the **oracle** positions of the planted motifs, so every number below is an upper bound for what
discovered features could give. Loss is the ordinary unweighted MSE in every position-level design; the emphasis is a
multiplier on the backward gradient (identity forward, `wt_pos.GS`). Masks are mean-normalised to 1.
Reference: recursive discovery + ridge recovers **40/40** motifs, rarest-10 10/10, excess MSE 0.125, in the same setting.

## Files
| script | what it tests | results (`results/`) |
|---|---|---|
| `wt.py` | per-sequence loss weights (1/sqrt f, capped 1/f, rare-10 x5, random control), plus affine / last-layer refit on unweighted data | `wt_*.tsv` (2 seeds) |
| `wt_pos.py` | gradient mask at the stem (or at three 80-position layers) only where a motif sits | `wtpos_*.tsv` (2 seeds) |
| `wt_path.py` | gradient scaled once at the readout, along every path from the feature | `wtpath_*.tsv` (2 seeds) |
| `wt_lay.py` | per-layer profiles (stem only, decay, flat, increase) and boosting a subset of motifs ("discovered") | `wtlay_*.tsv` (3 seeds) |
| `wt_sched.py` | staged schedule: lowest layer first, higher layers join over training | `wtsched_*.tsv` (3 seeds) |
| `wt_cred.py` | match gate, rate-matched random gate, shuffled weights, curriculum, weight strength, epoch cap, n = 3000, false-epistasis panel | `wtcred_*.tsv` (3 seeds) |

Each TSV row also stores the per-motif intervention effect ratios (`rr`). Seeds 41001, 41002, 41003. `fit_p`/`fit_g`/`fit_s` are
copies of `run.fit` whose only changes are the weights or masks. Verified: with a mask of ones the models reproduce `MiniAG`
exactly (zero loss and gradient difference), and a uniform mask of 3 scales the gradient of every layer from stem to decoder by
exactly 3 and the head by 1.

## Results (mean over seeds; recovered = functionally recovered motifs of 40; `rare10` = of the rarest 10 active)

**1. Where the emphasis goes decides everything.**
| design | seeds | recovered /40 | rare10 | rare effect ratio | excess MSE |
|---|---|---|---|---|---|
| unweighted | 3 | 4.0 (5, 4, 3) | 0 | 0.06 | 7.49 |
| per-sequence weights, oracle 1/sqrt f | 2 | 2.5 | 0 | 0.07 | 7.64 |
| per-sequence, rarest 10 x5 | 2 | 4.5 | 0 | 0.15 | 7.93 |
| stem-only position mask | 3 | 7.0 (9, 7, 5) | 0 | 0.11 | 6.81 |
| gradient scaled at three 80-position layers | 2 | 1.0 | 0.5 | 0.06 | 11.13 |
| end-to-end path, readout scaling, 1/sqrt f | 2 | 3.5 | 0 | 0.10 | 7.48 |
| **decay with depth, steep** (cumulative exponent 1, .5, .25, 0) | 3 | **12.0 (13, 9, 14)** | 0.3 | 0.19 | **5.46** |
| decay with depth, linear (1, .75, .5, .25) | 3 | 9.0 (5, 12, 10) | 1.0 | 0.23 | 5.74 |
| flat (same exponent at every layer) | 3 | 1.0 | 0 | 0.08 | 9.35 |
| increase with depth (.25, .5, .75, 1) | 3 | 1.7 | 0 | 0.05 | 8.62 |
| decay (linear) at rolled, i.e. wrong, positions | 3 | 4.7 | 0 | 0.08 | 7.87 |
| stem-only mask at random positions | 2 | 4.0 | 0 | 0.05 | 7.62 |

Gradient scales multiply along a path (the earlier three-layer design compounded to w^3 and collapsed training), so profiles
are specified as cumulative exponents. Position-specific, depth-decaying emphasis is the only design that clearly helps; flat and
increasing profiles are worse than no weighting. AdamW removes a layer's overall gradient scale, so a profile effectively sets the
feature-versus-background contrast per layer, large near the input and absent at the readout.

**2. Training length, sample size and weight strength (`wt_cred.py`, 3 seeds).**
| design | recovered /40 | rare10 | excess MSE | best epoch |
|---|---|---|---|---|
| unweighted, 30 / 60-epoch cap | 4.0 / 4.0 | 0 | 7.49 | 17 (stops early) |
| steep decay, 30-epoch cap | 12.0 | 0.3 | 5.46 | 30 (at the cap) |
| **steep decay, 60-epoch cap** | **14.3 (15, 13, 15)** | 0.7 | **5.31** | 46 |
| unweighted, n = 3000 | 1.7 | 0 | 9.18 | 6 |
| steep decay, n = 3000 | 4.7 | 0 | 9.07 | 22 |
| weight exponent gamma 0.25 / 0.5 / 1.0 (cap 20) | 9.0 / 12.0 / 5.3 | 0 / 0.3 / 0 | 6.68 / 5.46 / 8.35 | |

Weighted runs keep improving after the unweighted network has started to overfit (best epochs 30-56 against 13-21), so the
30-epoch cap understates the effect. Weight strength has an inverted U. At n = 3000 recovery roughly triples but excess MSE does
not improve.

**3. Common versus rare, with a "discovered" subset boosted x5 (`wt_lay.py`, 3 seeds).** Recovery of boosted (known) and
non-boosted (unknown) active motifs:
| boosted subset, profile | known recovered | unknown recovered | known ratio | unknown ratio |
|---|---|---|---|---|
| 12 most common, stem | 5.7 / 12 | 0.7 / 24 | 0.51 | 0.13 |
| 12 most common, linear decay | 7.0 / 12 | 0.3 / 24 | 0.51 | 0.07 |
| 12 rarest, stem | 0.0 / 12 | 3.7 / 24 | 0.12 | 0.25 |
| 12 rarest, linear decay | 0.0 / 12 | 5.7 / 24 | 0.24 | 0.27 |
| 12 random, linear decay | 2.0 / 12 | 4.7 / 24 | 0.32 | 0.25 |
Boosting helps the features that are boosted if they are common enough to carry signal, and does not spill over to features that
are not boosted. Boosting the 12 rarest motifs x5 recovered none of them: five-fold is not enough at about 70 carriers in 6000.

**4. The other-chat suggestions (confidence-weighted credit, match gating, curriculum, shuffled control; `wt_cred.py`, 3 seeds).**
| design | recovered /40 | rare10 | excess MSE | boosted fraction of occurrences |
|---|---|---|---|---|
| steep decay (ungated reference) | 12.0 | 0.3 | 5.46 | 1.0 |
| **gated by match**, 10% of misses also boosted | 6.0 (8, 5, 5) | 0 | 7.14 | 0.24 |
| gated by match, strict | 4.7 (6, 5, 3) | 0 | 7.16 | 0.14 |
| random gate, same number of boosts, +10% | 5.0 (7, 4, 4) | 0 | 6.98 | 0.23 |
| **shuffled weights** (same values, permuted across motifs) | 7.0 (9, 8, 4) | 0 | 6.50 | 1.0 |
| curriculum: 24 commonest motifs for 10 epochs, then all | 10.7 (8, 13, 11) | 0.7 | 5.62 | 1.0 |
- **Gating by match hurt.** The strict gate ends at the unweighted level and is no better than a random gate with the same number of
  boosts. On average over training only about 14% of occurrences match (the boosted fractions in the table include the random 10%), so most are never reinforced, which is the weakness the other chat predicted: reinforcing only
  matches never repairs misses. In this test the misses are where the emphasis is needed. The match criterion is crude (the two most
  selective stem channels, peak within +-2 positions), so this does not exclude a better-defined gate.
- **Shuffled weights keep part of the gain.** Permuting the weights across motifs gives 7.0, between unweighted (4.0) and correctly assigned
  (12.0); positions at wrong places give 4.7. So about 3 of the 8 gained motifs come from boosting true motif positions at all (partly a
  learning-rate rescaling effect, as the other chat warned) and about 5 depend on the rarity-based assignment.
- **A curriculum was neutral.** Common-first then all gave 10.7, slightly below the static design.
- **A staged schedule over training time did not beat static decay** (stagger 6.0, all-ramp 8.0, rolled-mask control 2.7). Both schedules end
  in the harmful flat profile.

**5. Does overweighting create false epistasis?** MR001 is additive, so the interaction f(ab) - f(a) - f(b) + f(0) should equal the generator's
own (from presence saturation); the residual RMS over 24 motif pairs x 64 reads is spurious interaction.
Mean RMS: unweighted 0.44; steep 0.48; gamma 0.25 / 1.0 0.49 / 0.52; steep at 60 epochs 0.54; n = 3000 unweighted 0.41, steep 0.49.
Paired by seed, overweighted minus unweighted is positive in 10 of 12 comparisons (mean about +0.07, +17%). The direction fits the prediction
that false epistasis grows with weight strength, but the effect is small against seed spread (sd 0.03-0.10), correlates with how much the network
has learned (r = 0.52 between motifs recovered and interaction error across all 39 runs), and does not shrink at larger n (0.49 at 3000, 0.48 at 6000).
Not established either way. The matched-context decorrelated-negative control was not run.

## What this does and does not show
- Position-specific gradient emphasis with a profile that decays with depth roughly triples recovery of this network (4 to 12-14 of 40) and cuts excess
  MSE by about 30%, and the same weights at the wrong positions give nothing. Per-read weights do not.
- Even so it recovers about a third of the motifs and none of the rare ones reliably; recursive discovery recovers all 40 with about 2.5e4 times
  fewer training FLOPs to a set point and about 1.5e3 times lower inference cost per sequence (`../learning_curve`), so this is an improvement to end-to-end training, not a competitor to discovery.
- All weights use the true motif positions. With discovered features the positions and weights are noisy; cross-fitting (discover on one fold,
  weight another) is required to avoid double use of the reads. Not yet tested.
- Not tested from the other chat: Adam m/sqrt(v) as a free confidence estimate, replicate-based per-edge confidence (bootstrap microbatches),
  probe-based layer reliability lambda_l, and seed replicates. The shuffled-confidence control, the curriculum and the match gate were.
- Three seeds with large spread (for example linear decay 5, 12, 10); no significance tests. One benchmark, one architecture, one n (plus n = 3000).
