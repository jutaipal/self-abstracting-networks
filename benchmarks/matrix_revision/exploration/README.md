# When should a candidate be allowed to move?

**Evaluate possible revisions before deciding how much a candidate can
predict.** In a fresh synthetic test with poor starting directions this
rescued eight genuine low-support features that early screening missed.
When supplied directions were already accurate, most benefit came from
changing the readout. The small yeast experiment did not beat ridge.

[Independent results and cost](RESULTS.md) · [Quadratic mobility bound](BARRIER.md) · [Joint operator](JOINT.md) · [Implementation](joint.py) · [Sequence pilot](YEAST.md)

## Independent test of early rejection

We froze a [second test](RESCUE.md) after observing differences on fixed
rotations. Independent continuous random coordinate errors were applied
to every unlabelled direction, leaving all target values unchanged.
At 120:1 with 1,024 rows, 13 of 72 genuine hidden features across 11
of the 24 seeds had initial model support below .10. A feature counts as
recovered when its squared error on independent private interventions
falls below half the true effect power. The two approaches that explored
before gating recovered eight, across eight seeds. Early gating recovered
none. The seed-clustered bootstrap interval on the difference in recovery
fractions was +.385 to +.857. This small denominator limits precision.

| Rows | Order of decisions | Recovered | Hidden | Net | Clean MSE | Large false responses |
|---:|---|---:|---:|---:|---:|---:|
| 1024 | Screen before exploring | 0/13 | .720 | .705 | .001544 | 1/1008 |
| 1024 | Explore then damp movement | 8/13 | .848 | .832 | .001191 | 1/1008 |
| 1024 | Explore with separate readout | 8/13 | .854 | .836 | .001181 | 1/1008 |
| 256 | Screen before exploring | 0/45 | .275 | .221 | .006615 | 2/1008 |
| 256 | Explore then damp movement | 2/45 | .340 | .285 | .006376 | 1/1008 |
| 256 | Explore with separate readout | 4/45 | .376 | .315 | .006253 | 1/1008 |

[Raw seed results](rescue/raw.tsv) · [Bootstrap summary](rescue/summary.tsv).
Large false responses exceed half the mean true hidden intervention
power for that seed. Continuous decoy MSE increased from 1.01e−6 to
1.25e−6 at 1,024 rows despite the same large-response count. At 256
rows the recovery difference interval included zero [0,.20]. There
is no evidence here that simply increasing exploration resolves limited
information.

## Mechanism and alternatives

* The local [split probe](explore.py) removes a feature's own predictive
  penalty when calculating how it could improve, while [refitting
  competitors](METHOD.md). Its fixed control freezes candidate motion.
* The [attention model](joint.py) scores alternative revisions conditional
  on the supplied features and their displacement derivatives. A within-
  feature softmax allocates attention. An extra inactive state determines
  predictive support. A joint head makes redundant predictors share credit.
  The screen arm scales proposal distances by current support, tangent
  evaluates the entire neighbourhood, and damped applies support to the
  proposed displacement after exploration. With symmetric proposals,
  early screening can reduce motion quadratically in the gate.
* The [initial parallel recurrence](FAILURE.md) amplified common
  directions. Joint fitting prevented that particular divergence. The
  current attention model uses recurrent products for inverses and a
  finite proposal bank. It compresses to one direction and cannot retain
  distinct modes, discover new inputs or implement permanent fragmentation
  and merging. The NumPy unroll is smooth. Outer-loop training is untested.

## Transfer and scope

On 5,197 yeast promoter inserts, positional mixture attention had grouped
out-of-fold R² .3563, below .3652 for tuned total-count ridge. A separate
[99-permutation test](yeast/permutation.tsv) gave null mean R² −.00454,
range −.00897 to −.00152 and one-sided empirical p=.01 for overall
association. This supplies no evidence that the proposed architecture
improves prediction over ridge or identifies real regulatory mechanisms.
Further scale-up should wait for a convincing gain over simple baselines.
A useful next test would preserve two distinct alternatives when
compression loses a bimodal response and charge both against a joint
validation criterion.

## Reproduction

The parent is matrix-predictive-credit at d94b02c. [Audit](audit.py) and
[output](audit.txt) cover the original 49,140 Linux fits and replay 12.
The audit recomputes archived means and omits a
newly generated 60-seed run. Protocols and development results are in
[PROTOCOL](PROTOCOL.md), [DEV](DEV.md), [ATTENTION](ATTENTION.md),
[JOINT_DEV](JOINT_DEV.md), [CONFIRM](CONFIRM.md) and
[DIAGNOSTICS](DIAGNOSTICS.md). All fits are synthetic except the
explicit yeast transfer. Use Python 3.10+, NumPy and SciPy for the
sequence grouping. Run from this directory with a new output directory.
The synthetic commands need only NumPy. All paths below are relative to
the checkout except the input/output arguments.

```bash
nohup bash reproduce.sh "$HOME/matrix-check" > "$HOME/matrix-check.log" 2>&1 &
```

Give the demo_train.txt path as a second argument for the optional yeast
replay. Its [source](https://github.com/de-Boer-Lab/random-promoter-dream-challenge-2022/blob/f7b2e197f673319aaae3ef460b7f9980f74304af/data/demo_train.txt)
and checksum are pinned. Use one writer per output directory. Rerun to
resume confirmation cells. The smaller follow-up panels replay in full.
The script writes a results archive. No workstation run is needed to
obtain the results above.
