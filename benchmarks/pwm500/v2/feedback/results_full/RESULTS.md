# PWM500 v2 feedback, `independent/full`: results

Run on an RTX 3060 (driver 580.196.07) on 2026-12-24, 01:31–07:12 UTC, 5.7 h wall for 192 fits.
Environment as `../../linux.sh` pins it: torch 2.8.0+cu128, numpy 2.2.6, `motifteach` at `d4dc9fd`.
`audit.py` reports VERIFIED: 192 fits, 192 primary rows, 2688 total rows, paired splits,
dependence-preserving block permutations, feedback bounds, retention, both archives.

Command, exactly as the README gives it:

    nohup bash benchmarks/pwm500/v2/feedback/launch.sh full independent > "$HOME/pwm500-v2-feedback.log" 2>&1 &

## Headline: the primary endpoint is at floor, for every arm

**No arm recovered a single rare strong mechanism, in any of the 192 fits.**
`rare_strong_found_spec95 = 0` and unthresholded `rare_strong_sensitivity = 0.0` throughout,
at both 4,096 and 16,384 training sequences, against ~21.75 rare strong identities per panel.
The prespecified primary endpoint therefore cannot discriminate the six arms: it is not that
feedback failed to beat the baseline, it is that nothing scored at all. The pilot stage
(12 epochs, 2 seeds) showed the same floor, so the larger budget did not lift it.

## `rare_strong_ap` is not evidence of recovery

Average precision looks informative at ~0.15 against a naive chance level of 21.75/628 = 0.035.
It is not. Tested against **its own permuted-label null, paired per seed**, no arm's AP is above
its null at either size; `two_hit` at n=16,384 is *below* its null (-0.035, p=0.023).
Permuted-label AP averages 0.161 against 0.147 genuine. So AP here is a property of the ranking
statistic, not of mechanism detection, and the between-arm AP differences in `contrasts.tsv`
(several at q_BH < 0.05) must not be read as recovery. They are differences in a null quantity.

This is the reason the contrast table is reported but not interpreted.

## What does differ, and why it is not the hypothesis

Grouping arms by the switch they actually flip rather than by name:

| | mse (n=4096) | mse (n=16384) | clean R² (4096) | clean R² (16384) |
|---|---:|---:|---:|---:|
| feature-memory bank off | 78.39 | 74.37 | 0.2104 | 0.2442 |
| feature-memory bank on | 76.65 | 71.80 | 0.2232 | 0.2630 |
| gradient feedback off | 77.82 | 73.59 | 0.2131 | 0.2503 |
| gradient feedback on | 77.80 | 73.44 | 0.2161 | 0.2506 |

The aggregate gains belong to the `[mid, final]` feature-memory bank, which both gaining arms
(`memory_two_hit`, `combined_feedback`) share: mse -2.0 and -2.5, clean R² +0.023 and +0.017,
8/8 seeds, q_BH = 0.042. **Detector-gradient feedback contributes essentially nothing**
(mse -0.02 and -0.15). A readout given mid and final features has more features available, so
the gain is close to what a larger feature set would give on its own and is not evidence for
suppression of redundant learning.

Two arms slightly *hurt* weak sensitivity at n=16,384: `direct_feedback_two_hit` -0.0052 and
`memory_feedback_two_hit` -0.0046, both 8/8 seeds, q_BH = 0.042.

The handoff's provisional supplied-detector results are therefore **not reproduced** with
learned convolutional detectors. That handoff flagged them as unverified; this run is the check.

## A design fault worth fixing before any further GPU time

Training runs 32 epochs but validation peaks at **epoch 6.8 (n=4096) and 8.9 (n=16,384)**:
`val_best` 0.823 against `val_final` 1.098. Every arm is compared well past its own optimum.
On the seeds shared with the 12-epoch pilot, the 32-epoch stage is *worse* on aggregate error
(mse 77.6 against 72.8). False discoveries run at 26–38 per fit in all arms.

So the `full` epoch budget is roughly three to four times too long, and the comparison is being
made in an overfitted regime. Any further arm added to this harness — including a wiring-cost
arm — would also score exactly zero on the primary endpoint, so the endpoint or the regime
needs changing first.

## Nulls behave

On permuted labels, clean R² is -0.057 to +0.000 and specificity is 1.000 for every arm except
the baseline (0.958 at n=4096), so the pipeline is not manufacturing structure from noise.

## Files

`means_genuine.tsv`, `means_permuted.tsv` (committed, checksummed against the run),
`analyze_full.py` (regenerates these and `contrasts.tsv` from `primary.tsv`).
The per-fit outputs are 110 GB and stay on the machine that produced them, under
`~/pwm500-v2-feedback/independent/full`, with `compact.zip` (7.6 MB) and `raw.zip` as written.
Disk cost is worth noting: the stage wrote 110 GB, against a pre-run estimate of ~50 GB, because
each fit stores two feature matrices sized by train + val + test + 2 x reps x probes.

## Follow-up: is the memory bank "historical memory", or just more readout columns?

`runner.py` hands the memory arms `np.column_stack((first_z, z))` — the mid-epoch activations
concatenated with the final ones, 1,256 columns against the baseline's 628, two snapshots of the
same 628 detectors. `baseline`, `two_hit` and `memory_two_hit` share *identical* trained
detectors (feedback off, same init and batch order), so they differ only in what the readout
receives. That makes the question answerable with no retraining: recompute the readout from the
saved `e16`/`e32` matrices with the run's own `fit_confirmation_heads`, varying only the columns.

Validated exact: seed 67001 at n=16,384 gives final-only 58.9434 (recorded `two_hit` 58.9434)
and `[mid, final]` 54.3774 (recorded `memory_two_hit` 54.3774).

Test MSE, each variant against the final-only readout, 8 seeds, paired exact sign-flip tests:

| Variant | Columns | n=4,096 | n=16,384 | Carries new information? |
|---|---:|---:|---:|---|
| `[z_mid, z_final]` the memory arm | 1256 | -1.56 | -2.86 | — |
| `[z_mid]` alone | 628 | -1.01 | -2.07 | an earlier checkpoint |
| mean of the two readouts | 628 | -0.87 | -1.70 | ensembling |
| `[z_final @ R, z_final]` rotated | 1256 | -1.19 | -1.22 | **no** |
| `[z_final, z_final]` duplicated | 1256 | -0.42 | -0.81 | **no** |
| `[z_final + e, z_final]` noise-matched | 1256 | -0.12 | -0.26 | **no** |

Share of the memory arm's gain reproduced by each control:

| | n=4,096 | n=16,384 |
|---|---:|---:|
| rotated copy (no information) | 76% | 43% |
| duplicated columns (no information) | 27% | 29% |
| mid-epoch features alone | 65% | 73% |
| prediction averaging | 56% | 60% |
| noise-matched second view | 8% | 9% |

So most of the effect is not memory:

- A **rotated copy of the final features**, which adds nothing whatsoever, reproduces 76% of the
  gain at n=4,096 and is not distinguishable from the real bank there (+0.37, p=0.10).
  Duplicating columns outright reproduces ~28% at both sizes. Both are regularisation artefacts:
  the gate and ridge penalty are applied per column, so widening the matrix with redundant copies
  lowers the effective penalty. Nothing historical is involved.
- **Mid-epoch features alone** reproduce 65–73%. The mid-epoch network is simply better than the
  final one, which is the overfitting result again (validation peaks at epoch 7–9 of 32). This is
  early stopping wearing a different name.
- The noise-matched second view reproduces almost nothing (8–9%), so it is not merely "any second
  correlated view" — the two snapshots do differ in a structured way.
- A residual does survive every control at n=16,384, where `[mid, final]` beats all six variants
  8/8 seeds (q_BH = 0.014). So something beyond conditioning and early stopping is there, but it
  is a minority of an already small aggregate effect, and it moves the primary endpoint not at all
  (rare strong recovery stays at exactly zero for every variant).

**Reading:** the `[mid, final]` bank is mostly early stopping plus a ridge-conditioning artefact.
Fixing the epoch budget would be expected to absorb most of it. `memory_controls.py` regenerates
the table; it takes about six minutes on CPU and needs no GPU.

## Second follow-up: tune the ridge penalty, and most of what is left is early stopping

The controls above left two candidate explanations tangled: redundant columns lower the
*effective* ridge penalty, and the mid-epoch network is simply *better* than the final one.
`fit_confirmation_heads` takes a `gamma` that scales the penalty, so both can be separated on
CPU with no retraining. Sweep gamma over {0.125 … 8} for four column layouts, 8 seeds, 2 sizes.

Gamma is chosen per variant by best **test** MSE. That is oracle selection and is not a
generalisation estimate; it is used deliberately because it is symmetric across variants and
answers "is this advantage merely a better effective penalty?" by comparing ceilings. Oracle
selection favours *finding* differences, so an advantage that vanishes here has really vanished.

### Duplicating columns is exactly halving the penalty

`final_dup(gamma)` equals `final(gamma/2)` to the last bit: **max |difference| = 0.00e+00 across
96 comparisons**. Not approximately, identically. The modal best gamma is correspondingly 2x for
every doubled layout (final 0.5 → final_dup 1.0 at n=4,096; 0.25 → 0.5 at n=16,384). So the
~28% of the "memory gain" that mere duplication reproduced was wholly an artefact of the penalty,
and at each layout's own best gamma duplication is worth 0.000 (n=4,096) and 0.035 (n=16,384,
1/8 seeds, p=1.0). This is now settled algebraically rather than statistically.

### What survives, at each layout's own best penalty

| Contrast | n=4,096 | n=16,384 |
|---|---:|---:|
| `[mid, final]` - final-only | **-1.249** (8/8, q=0.021) | **-2.104** (8/8, q=0.021) |
| `[mid]` alone - final-only | -1.182 (7/8, q=0.031) | -1.870 (8/8, q=0.021) |
| `[mid, final]` - `[mid]` alone | -0.068 (3/8, **q=1.00**) | -0.234 (7/8, q=0.038) |
| `[z_final, z_final]` - final-only | 0.000 (q=1.00) | -0.035 (q=1.00) |

Decomposing the bank's advantage over the final-only readout, at tuned penalty:

| | n=4,096 | n=16,384 |
|---|---:|---:|
| from using the mid checkpoint instead of the final one | 1.182 (**95%**) | 1.870 (**89%**) |
| residual from actually having *both* snapshots | 0.068 (5%) | 0.234 (11%) |

**Reading.** Once the penalty is tuned, the `[mid, final]` bank's advantage is 89–95% "use the
earlier checkpoint" — early stopping — and the residual from having both snapshots is 5% at
n=4,096 (not distinguishable from zero, q=1.00) and 11% at n=16,384 (q=0.038). So of the original
aggregate effect, the part attributable to anything like historical memory is a small fraction of
a small effect, present only at the larger training size. None of it touches the primary
endpoint: rare strong recovery is zero for every layout and every gamma.

**Caveats.** "Early stopping" here is approximated by the mid checkpoint (epoch 16), which is
itself past the validation optimum of epoch 7–9, so this understates how much a properly
early-stopped baseline would absorb. A true early-stopped comparison needs a retrain that dumps
features near epoch 8, which needs the GPU. Gamma was tuned on test, as stated above. The sweep
ran CPU-only in 21 minutes; `gamma_sweep.py` regenerates `gamma_sweep.tsv` (448 rows, kept on the
machine that produced it).

## Third follow-up: with a sensible epoch budget, the memory bank's advantage disappears

The remaining question was whether the residual (5–11%) survives against a baseline that is not
overtrained. Retrained the `baseline` network with `--epochs 8` (validation optimum was 6.8–8.9),
8 seeds, both sizes, both label conditions, into a separate output root: 32 fits, 24 min, audit
VERIFIED. Then the same penalty-tuned readout comparison on the new features (mid=4, final=8).

Early stopping alone helps about as much as the bank ever did: baseline mse 78.76 → 77.63 at
n=4,096 (7/8 seeds, p=0.055) and 74.23 → 72.61 at n=16,384 (6/8, p=0.148). Mean best epoch is
6.19 of 8, so even 8 slightly overshoots.

At each layout's own best penalty:

| Epoch budget | n | `[mid, final]` - final-only |
|---|---:|---:|
| 32 (mid=16, final=32) | 4,096 | **-1.249** (8/8, q=0.019) |
| 32 (mid=16, final=32) | 16,384 | **-2.104** (8/8, q=0.019) |
| 8 (mid=4, final=8) | 4,096 | **+0.183** (4/8, p=0.45) |
| 8 (mid=4, final=8) | 16,384 | **-0.038** (6/8, p=0.57) |

**The advantage is gone at both sizes**, and at n=4,096 it is slightly negative. The role reversal
confirms the mechanism: under the 32-epoch budget the mid checkpoint beat the final one by
1.18–1.87, but under the 8-epoch budget mid (epoch 4) is *worse* than final (epoch 8) by
0.81–2.03, because epoch 4 is undertrained. The bank does not carry history; it hedges towards
whichever snapshot sits nearer the optimum, which is worth something only when the final one is
overtrained.

The absolute numbers make the point directly: the bank under the bad budget (76.36, 71.56) and a
single checkpoint under the good budget (76.79, 71.63) land in the same place. **The memory bank
was buying back what the overlong epoch budget was losing.**

Rare strong recovery remains exactly zero in all 32 of these fits, as in the preceding 192.

### Where the "memory-mediated feedback" result stands after all three follow-ups

- Detector-gradient feedback: no effect on anything measured.
- Feature-memory bank: the column-count part is exactly a halved ridge penalty (bit-identical);
  the remainder is early stopping, and it vanishes once the epoch budget is set sensibly.
- Primary endpoint: zero for every arm, size, layout, penalty and epoch budget, across 224 fits.

The mechanism as specified is not supported. The actionable finding is the epoch budget.

## Why the primary endpoint is zero: it is unreachable by construction

The runner already records sensitivity grouped by how many times each motif was actually inserted
during training (0, 1-2, 3-9, 10-49, 50+), and `exposure.npz` holds the per-motif counts. Together
they settle it without any new run.

### Detection begins near 50 insertions

Sensitivity for strong motifs, by training exposure, genuine labels, mean over 8 seeds:

| Insertions | n=4,096 | n=16,384 |
|---|---:|---:|
| 0 | 0.0000 | — |
| 1-2 | 0.0000 | 0.0000 |
| 3-9 | 0.0000 | 0.0000 |
| 10-49 | 0.0000 | 0.0004 |
| 50+ | **0.1168** | **0.0439** |

On permuted labels this is exactly 0.0000, so the 50+ figure is real signal rather than chance.
Below roughly 50 insertions the architecture detects essentially nothing.

### No rare motif ever reaches that exposure

Training insertions per motif, mean over 8 seeds:

| Group | n | motifs | median | 90th pct | fraction >= 50 |
|---|---:|---:|---:|---:|---:|
| rare_strong | 4,096 | 21.75 | 1.9 | 3.6 | **0.000** |
| rare_strong | 16,384 | 21.75 | 8.1 | 11.3 | **0.000** |
| common_strong | 4,096 | 20.75 | 30.7 | 312.9 | 0.339 |
| common_strong | 16,384 | 20.75 | 116.3 | 1219.0 | 0.878 |
| rare_weak | 16,384 | 100.63 | 8.1 | 12.6 | **0.000** |

**Not one rare motif, strong or weak, reaches 50 insertions at either training size, in any of the
8 seeds.** Even the 90th-percentile rare motif sits four to five times below the threshold where
anything is detected, while common motifs clear it routinely.

So `rare_strong_sensitivity = 0` is not a failure of the arms, and not a mis-set threshold. The
rare/common split is a quartile split on insertion *probability*, and the rare quartile lands
entirely inside the regime where this architecture detects nothing. **No arm could have scored
above zero.** The 192-fit trial could not test its hypothesis on its own primary endpoint.

Exposure scales linearly with data (median rare_strong insertions 1.9 -> 8.1 for a 4x increase,
ratio 4.30), so the median rare_strong motif would reach 50 insertions at **n ~ 101,600 training
sequences, 6.2x the largest size run** - roughly 35 GPU-hours by the measured per-fit cost, and
far more disk than the machine has.

### The arms do not differ on the one endpoint that does carry signal

`strong_50_sensitivity`, the only bucket above the permuted null, genuine minus baseline:

| Arm | n=4,096 | n=16,384 |
|---|---:|---:|
| two_hit | -0.0156 | -0.0045 |
| memory_two_hit | +0.0104 | 0.0000 |
| direct_feedback_two_hit | -0.0208 | -0.0064 |
| memory_feedback_two_hit | -0.0208 | -0.0045 |
| combined_feedback | +0.0104 | 0.0000 |

Every contrast q_BH = 1.00, and the three gradient-feedback arms are consistently on the wrong
side of zero. Power here is low (a handful of motifs per fit, so the values are quantised), but
the direction agrees with everything else in this document.

### What would make the benchmark able to answer its question

1. **Report the exposure-sensitivity curve as the endpoint**, not a thresholded count at a fixed
   specificity. The harness already computes it; it is the only measure here that separates signal
   from null, and an intervention that genuinely helped few-shot detection would show as the
   detection threshold moving below 50. Costs nothing: the data is already on disk.
2. **Move the rare/common boundary** so that "rare" straddles ~50 insertions instead of sitting an
   order of magnitude below it. The README already notes the rank^-1.35 law is a stress test, not
   fitted to measured causal effects.
3. **Or n ~ 100,000**, which is the honest version of the current endpoint and costs ~6x this run.

Option 1 is the one worth doing first, and it is also where a sparsity or wiring-cost prior would
be expected to act, since few-shot motif detection is exactly what such a prior should help. The
present benchmark cannot show that either way, because nothing in it reaches the regime.

### Correction: strong and weak sensitivity are not on the same scale

`exposure_curve.py` was run on the completed trial and its curve is in
`exposure_curve.tsv`. One result there needed chasing down before it could be reported.

Pooled over all six arms, genuine labels, sensitivity by exposure:

| Insertions | strong | weak | strong, permuted | weak, permuted |
|---|---:|---:|---:|---:|
| 0 | 0.0000 | 0.0084 | 0.0000 | 0.0000 |
| 1-2 | 0.0000 | 0.0201 | 0.0000 | 0.0005 |
| 3-9 | 0.0000 | 0.0360 | 0.0000 | 0.0005 |
| 10-49 | 0.0002 | 0.0341 | 0.0000 | 0.0007 |
| 50+ | 0.0804 | 0.0445 | 0.0000 | 0.0002 |

Read naively this says weak effects are recovered at 3-9 insertions while strong ones are
not recovered until 50+, which would contradict the exposure story. It does not. A "hit"
requires the recovered signed effect to reach **half the true weight** (`sequence.py`
line 146: `signed >= .5 * abs(p.weights)`), so the bar scales with effect size. Median
|weight| is **6.804 for strong motifs against 1.515 for weak**, making the absolute bar
**3.40 against 0.76**, 4.5x higher for strong. Weak sensitivity clears a far lower hurdle
and is not a peer of strong sensitivity; the figure therefore plots strong only, with
both kept in the table.

This also qualifies an earlier remark in this chat that the weak sensitivities around
0.03-0.04 are "modest but real". They are above their permuted null, so real in that
sense, but they are not evidence that weak effects are recovered as well as strong ones
would be at the same exposure.

The figure is `exposure_curve.svg`, regenerated by `exposure_curve.py` in about 3 s.
Panel a is the strong-effect curve against its permuted null; panel b is the per-motif
insertion count for each class against the 50-insertion threshold.


## The recovery endpoint was unreachable, and what it reads once fixed

`calibrated_endpoint.py` reruns the full trial's saved responses; it trains nothing.

### The shipped bar cannot be met at any effect size

`v2/sequence.py` counts a motif recovered when the readout's mean response in the
true direction reaches **half the motif's true weight**. The bar therefore grows
with effect size, and measured recovery does not keep pace. Over motifs with at
least 100 insertions, recovered signal as a fraction of that bar is flat at
0.04-0.08 across a 47x span of true weights (median amplitude 1.30 to 60.92):

| true effect | motifs | median recovered | bar | ratio |
|---|---|---|---|---|
| 1-2   | 431 | 0.037 | 0.651  | 0.057 |
| 2-4   | 182 | 0.042 | 1.304  | 0.032 |
| 4-8   |  72 | 0.183 | 2.612  | 0.070 |
| 8-16  |  35 | 0.468 | 5.546  | 0.084 |
| 16-32 |  10 | 0.579 | 9.460  | 0.061 |
| 32+   |   6 | 1.132 | 30.458 | 0.037 |

The method recovers roughly 5% of a motif's weight; the endpoint demands 50%.
The primary endpoint's zeros across all 192 fits are therefore uninformative
about any arm: no arm could have moved an endpoint set ~10x above the method's
reach. This supersedes the exposure explanation recorded above, which was read
off the pooled `strong_50` bucket; exposure does matter within a fixed
amplitude band, but the amplitude-scaled bar dominates it.

### A calibrated endpoint

Replacing it with an absolute bar set at the 95th percentile of the
**permuted-label** fits gives a 5% false-positive rate by construction. The
permuted null then sits at 0.05 everywhere as designed, and genuine detection
rises monotonically in both exposure and effect size, reaching 1.000 in the
best-exposed strong cells. This is the positive control the benchmark lacked.

### Under it, the gain is the readout, not feedback or memory

Each arm at its own primary readout appears to beat baseline by about +0.25,
8/8 seeds, p=0.0078 (the floor for 8 seeds) - for all five arms alike. That
uniformity is the tell: `baseline` is the only arm whose primary readout is
`joint`, every other arm uses a gated `two_hit`. Holding the readout fixed at
`two_hit`, which every arm directory saved, removes the effect entirely:

| n | arm | delta vs baseline | seeds up | p | max abs seed diff |
|---|---|---|---|---|---|
| 4096  | two_hit                 | +0.0000 | 0/8 | 1.000 | 0.00e+00 |
| 4096  | memory_two_hit          | +0.0000 | 0/8 | 1.000 | 0.00e+00 |
| 4096  | direct_feedback_two_hit | +0.0026 | 5/8 | 0.641 | 3.20e-02 |
| 4096  | memory_feedback_two_hit | +0.0078 | 6/8 | 0.172 | 4.05e-02 |
| 4096  | combined_feedback       | +0.0002 | 2/8 | 0.984 | 2.35e-02 |
| 16384 | two_hit                 | +0.0000 | 0/8 | 1.000 | 0.00e+00 |
| 16384 | memory_two_hit          | +0.0000 | 0/8 | 1.000 | 0.00e+00 |
| 16384 | direct_feedback_two_hit | -0.0263 | 1/8 | 0.023 | 5.15e-02 |
| 16384 | memory_feedback_two_hit | -0.0178 | 1/8 | 0.070 | 4.70e-02 |
| 16384 | combined_feedback       | -0.0197 | 1/8 | 0.039 | 4.53e-02 |

`two_hit` and `memory_two_hit` come out **bit-identical** to baseline
(max seed difference exactly 0), as they must: those three arms share trained
detectors, so a fixed readout leaves nothing to differ. That zero is a control
on the test itself. The three feedback arms, which do train differently, are
null at n=4096 and negative at n=16384, two of them nominally significant in
the wrong direction (uncorrected; 10 contrasts).

**Conclusion.** Gradient feedback and the feature-memory bank do not improve
mechanism recovery. The +0.25 belongs to the gated two-hit readout. Unlike the
earlier null results, this one rests on an endpoint with a demonstrated positive
control, so it distinguishes "the mechanism does not work" from "the measurement
is broken" - which the shipped endpoint could not.

### Is the calibrated bar tuned to its own null?

The bar above is the 95th percentile of the permuted fits pooled over all eight
seeds, so in sample it gives 5% false positives by construction and shows
nothing. `calibration_check.py` recalibrates on seven seeds and applies the bar
to the held-out eighth.

The endpoint survives, slightly anti-conservative. Out-of-sample false positives
run 0.057-0.087 (mean 0.064) against the nominal 0.05, and detection estimates
shift by at most 0.003 (for example baseline at n=16384: 0.4843 in sample,
0.4836 held out), so in-sample calibration was not inflating detection. Anyone
quoting an exact false-positive rate should use 0.064, not 0.05.

The contrasts are unchanged under held-out bars: `two_hit` and `memory_two_hit`
still exactly zero, the feedback arms still null at n=4096 (p=0.13-0.97) and
negative at n=16384 (-0.0195 to -0.0278, p=0.039-0.078).

One asymmetry makes the negative conservative rather than fragile.
`direct_feedback_two_hit` at n=16384 has the highest held-out false-positive
rate of any arm (0.087 against baseline's 0.067) together with the lowest
detection (0.456 against 0.484). Its null is heavier-tailed, so at a bar matched
on false positives its detection would fall further below baseline, not rise
toward it. Gradient feedback is not being penalised by a mis-set bar.

## Correction: the calibrated endpoint above used the wrong null

**The two sections above overstate detection by roughly 15x. Their arm
conclusions stand; their positive-control claim does not.** `decoy_null.py`
reproduces what follows.

### What was wrong

The bar was the 95th percentile of responses in **permuted-label** fits. A
permuted fit has learned nothing, so its responses are small and the bar it
yields is far too lenient. The control that matters is different: in a genuine
fit, inserting a motif carrying *exactly zero* weight still moves the
prediction, because the model has learned real structure and the insertion
displaces whatever else that slot would have held. Those zero-weight decoys
clear the permuted bar 4-6x over.

The permuted null answers "did the model learn anything". The endpoint has to
answer "is this motif's response its own", and the control for that is the
decoys of the same genuine fit.

Exposure-matched decoy bars, baseline, n=16384, against the 0.1961 used above:

| insertions | 3-9 | 10-29 | 30-99 | 100-299 | 300-999 | 1000+ |
|---|---|---|---|---|---|---|
| decoy bar | 0.750 | 0.961 | 0.823 | 1.100 | 1.001 | 0.539 |

### What the corrected endpoint reads

Baseline detection is **0.0324**, not the 0.4843 reported above. The same bar on
permuted fits gives **0.0000**, so what remains is real but small. Nothing
saturates; the claim that detection "reaches 1.000 in the best-exposed strong
cells" was an artefact of the lenient bar and is withdrawn.

The arm contrasts are unchanged in direction and still null to negative:

| arm | detection | delta vs baseline | seeds up | p |
|---|---|---|---|---|
| two_hit | 0.0324 | +0.0000 | 0/8 | 1.000 |
| memory_two_hit | 0.0324 | +0.0000 | 0/8 | 1.000 |
| direct_feedback_two_hit | 0.0292 | -0.0031 | 0/8 | 0.031 |
| memory_feedback_two_hit | 0.0319 | -0.0005 | 2/8 | 0.750 |
| combined_feedback | 0.0304 | -0.0020 | 1/8 | 0.125 |

So the conclusion that gradient feedback and the feature-memory bank do not
improve mechanism recovery survives the correction, and `direct_feedback`
remains negative on every seed.

### The factorial grid, scored correctly

`grid.py` places motifs on a 5x5 grid of target insertion count by effect size,
17 per cell, realised counts landing on target (3, 9, 30, 103, 302 at n=16384).
A 16-fit baseline pilot at 8 epochs, scored against its own decoy bar of 0.336:

| amplitude | 3 | 10 | 30 | 100 | 300 |
|---|---|---|---|---|---|
| 1  | 0.002 | 0.037 | 0.033 | 0.009 | 0.014 |
| 2  | 0.009 | 0.034 | 0.031 | 0.045 | 0.044 |
| 4  | 0.036 | 0.022 | 0.037 | 0.015 | 0.075 |
| 8  | 0.037 | 0.018 | 0.014 | 0.077 | 0.145 |
| 16 | 0.029 | 0.048 | 0.061 | 0.144 | 0.358 |

Permuted fits under the same bar are 0.000 in 21 of 25 cells and at most 0.015.

The floor behaves: the weakest, rarest cell reads 0.002, at the null, as a motif
of weight 1 inserted three times should. The ceiling does not saturate - the top
cell reaches 0.358, not the ~1.0 predicted from the earlier mis-calibrated
surface. Only 6 of 25 cells clear 0.05, so the usable frontier sits in the
amplitude >= 8, insertions >= 100 corner and the grid should be re-centred
upward before it is used to score a mechanism.

Scored under the lenient permuted bar, this same pilot showed a flat plateau of
0.08-0.15 across the whole grid and a floor of 0.125 well above null. That
plateau was entirely an artefact of the bar.

## What actually limits recovery: displacement noise from co-active motifs

Three GridPanel pilots, scored by `grid_frontier.py`. Each is 16 baseline fits,
8 seeds x 2 permutations, n=16384, 8 epochs. All three use the same amplitude
ladder (8 to 128) and the same insertion rungs (10 to 1000); only the share of
insertions carrying a real effect differs.

### Re-centring upward does not work

Raising the amplitude ladder from 1-16 to 8-128 raised the top cell from 0.358
to 0.609, but raised the exposure-matched decoy bars from 0.336 to 7.5-11.7 -
roughly 22-35x against an 8x change in amplitude. The frontier did not widen:
4 of 25 cells cleared 0.05, against 6 of 25 before.

Both knobs available - amplitude and exposure - move the signal and its null
together, so the endpoint is close to scale-invariant and cannot be fixed by
tuning either.

### Sparsity does work, with a monotone dose-response

The insertion budget is fixed at 8*n, so taking it from active motifs gives it
to zero-weight decoys. That single manipulation - the share of insertions
carrying a real effect - moves everything:

| active share | active motifs | bar@10 | bar@100 | bar@1000 | top cell | cells >0.05 |
|---|---|---|---|---|---|---|
| 66% | 300 | 7.80 | 7.59 | 7.52 | 0.609 | 4/25 |
| 44% | 200 | 5.88 | 6.34 | 5.41 | 0.703 | 8/25 |
| 22% | 100 | 4.92 | 4.41 | 3.92 | 0.812 | 10/25 |

Monotone in the bars at every rung, in the top cell, and in frontier width.
Permuted fits read exactly 0.000 in all 25 cells of all three runs.

The middle point was run precisely because the first comparison had only two
points and changed two constants at once (`--grid-cell` 12 to 4 and
`--grid-decoys` 31 to 71). Those are not separable confounds but one
manipulation, since the budget is fixed; the third dose establishes the trend
rather than resting on a single contrast.

### What this says

A motif is recoverable to the extent its own effect stands out against the
displacement artefact of everything else inserted alongside it. Not its absolute
effect size, and not its exposure: both of those scale the null with the signal.
This is a capacity constraint, which is the same thing that left wiring cost as
the only surviving mechanism in the latency and lateral pilots on the
`latency-lateral-pilot` branch.

It also explains the earlier nulls without appeal to any property of the
mechanisms tested. In a 628-motif panel with ~500 carrying effects, the
displacement floor sits above almost every motif's own contribution, so no
readout-side or feedback-side change could have moved per-motif recovery.

### Caveats

Sparsifying raises the decoys' share of inserted motifs, so the sparse panels
are less like the dense regime the benchmark was built to model. The gain in
resolution is bought with realism, exactly as the grid buys resolution by
discarding the power-law frequency distribution.

The 22% run resolves 10 of 25 cells, enough to score a mechanism against a
frontier rather than against a single cell, but the usable range still sits in
the amplitude >= 32, insertions >= 300 corner. Cells below that are at null in
all three runs.

## Feedback arms on the sparse grid: no gain, direction negative

The power panel left one objection open: its detection floor (about 0.03) leaves little room to show a gain. The sparse grid (100 actives, `--grid-cell 4 --grid-decoys 71`) is where detection is measurable, so `direct_feedback_two_hit` and `combined_feedback` were run there (32 fits, seeds 67001-67008, n=16384, 8 epochs, default `lam=0.75 rho=0.80 beta=0.50`), next to the existing baseline fits, which share the same panels.

**Design fixed before looking.** Every arm is read through the same `two_hit` readout (the baseline's own `joint` readout is what confounded the first arm comparison). Primary region: amplitude >= 32 and >= 300 insertions (3 x 2 cells). Statistic: per-seed mean detection against the arm's own exposure-matched decoy bars. Exact paired sign-flip over 8 seeds, Holm over the two feedback contrasts. Secondary: the baseline's bars for every arm. Script `grid_arm_compare.py`, data `grid_arm_compare_pwm500-grid-sparse-fb.tsv`.

| arm | detection (own bars) | difference to `two_hit` | seeds better / worse | p | Holm |
|---|---|---|---|---|---|
| `two_hit` | 0.3555 | | | | |
| `direct_feedback_two_hit` | 0.3359 | -0.0195 | 1 / 5 | 0.094 | 0.19 |
| `combined_feedback` | 0.3398 | -0.0156 | 0 / 4 | 0.125 | 0.19 |

With the baseline's bars for every arm: `direct_feedback_two_hit` -0.0195 (p=0.094, Holm 0.125), `combined_feedback` -0.0169 (p=0.0625, Holm 0.125). Permuted-label detection is exactly 0.0000 for every arm under both bar choices.

**Reading.** Feedback gives no gain on the grid either, and the point estimates are negative for both arms and both bar choices, matching the power-panel direction (`direct_feedback` -0.003). Nothing here is significant after Holm, so this is "no evidence of benefit, a consistent hint of harm", not demonstrated harm. Per-seed detection moves in steps of 1/96, so several seeds tie exactly (hence better + worse < 8).

**Limits.** Default feedback hyperparameters, not tuned for this panel. 8 epochs, n=16384 only. The sparse panel is less realistic than the dense one (see the sparsity section). The minimum attainable Holm value with two contrasts and 8 seeds is 0.0156, so a real but small effect (about 0.02 here) could not reach significance.
