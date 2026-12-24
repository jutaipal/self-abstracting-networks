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
