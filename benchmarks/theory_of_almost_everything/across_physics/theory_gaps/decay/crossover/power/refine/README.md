# Recovering the missing ISCA contrasts

1 January 2027 · [Plan](PLAN.md) · [Retention follow-up](RETENTION.md) · [Decisions by cohort](final.tsv) · [Original investigation](../README.md) · [Prompt archive](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-01-isca-recovery.md)

[Follow-up on weak effects, the FRME false alarm and the topological peeler](../weak/README.md)

**All 30 requested cases were recovered.** The previous 258/288 became 288/288. The 30 scenarios represent 15 noise draws used twice, once with a site effect and once with both effects. All 30 forecasts improved on the held-out tail. Both methods made the same one false assignment in 4,992 common-response controls. The real radon records still do not identify the origin.

## Why the old rule stopped

The [30 misses](misses.tsv) all passed the likelihood and replication checks. At the earlier ECO station there were only 78 training, 23 screen and 22 confirmation observations on the counter later used at ISCA. Several consecutive temperature readings were equal. Subtracting a separate mean in each short block removed much of the useful variation.

For a pair of histories let S₀ and S₁ denote their sums of squared, centered temperature changes. The precision of the difference of fitted slopes, up to a common noise variance, is I = S₀ S₁ / (S₀ + S₁). Across the three development portions the ISCA site comparison had 52.70 units available. Centering within 20 chronological blocks retained 19.76 units (37.5%). Balancing temperature changes within groups retained 97.4%. The other five primary comparisons already retained 71–89% in time order.

An [exploratory autoregressive interval method](pilot.py) separated the two slopes on only 16/32 of the target site-only runs. The [grouping pilot](balance.py) cleared the sign test in 32/32. [Exploratory scores](exploration.tsv) used the known site-only scenarios. The development label `fresh` refers to the previous study and is retrospective here.

## What changed in H-ASA

Use [decide_augmented](../../../../../../../../san/hasa/stratified_response.py) for this sparse three-edge design. The previous `decide_matched` remains available. Each function takes the original train, screen and confirmation arrays. Both use the identical four training regressions. The user supplies which labels index a station and a counter.

1. Keep any component already supported by the chronological rule. For a missing component, only try a second grouping if the time blocks lose over half the available information and regrouping would increase it. This choice uses assignments and temperatures. Neither outcomes nor station names determine the partition.
2. Within each assignment and development portion, sort by temperature change, then distribute successive readings forward and backward over the groups. Keep 12, 4 and 4 disjoint groups. The original chronological splits remain intact. Only the ISCA site contrast qualified here.
3. Require both out-of-training gains and the original complexity cost. Require two-sided sign probability at most 2⁻¹⁴ on the balanced groups and at most 1/320 on the time groups. The second route therefore allows weaker chronological evidence **only together with** strong stratified evidence. Veto additional calls if a pooled residual Ljung–Box diagnostic gives nominal p < 0.001 or is unavailable.
4. Keep the final 30% of every assignment for prediction checks. The trial records are scored by the same training-only coefficients under each rule.

The stratified test alone can break dependence between nearby observations. Its sign-flip probabilities require independent, symmetric contributions under the null. Passing a residual check cannot establish those assumptions. With two opportunities to add a component, the union bound on the affected contrast can be twice the original bound if both tests are calibrated. The observed false-positive comparison is empirical. It gives no guarantee for arbitrary dependent data.

## Results and failed alternatives

| Known-truth scenarios | Matched | Stratified replacement | Final combination |
|---|---:|---:|---:|
| Previous strong targets, three schedules | 258/288 | 288/288 | 288/288 |
| Earlier strong controls, three schedules | 262/288 | 288/288 | 288/288 |
| New strong, three schedules | 506/576 | 570/576 | 570/576 |
| New weak, three schedules | 329/576 | 329/576 | 329/576 |
| Both strong with persistent noise, three schedules | 81/96 | 64/96 | 81/96 |
| Final challenge, strong ISCA | 282/384 | 362/384 | 366/384 |
| Final challenge, both strong with persistent noise at ISCA | 43/64 | 0/64 | 43/64 |

Entries are exact component sets. The first new three-schedule trials tested the [frozen stratified selector](https://github.com/jutaipal/self-abstracting-networks/commit/33cdfab53ba9d28ec87c13f9c0c5c11b79b05473). The 17 lost calls under persistent noise motivated retaining earlier components. The [final combination](https://github.com/jutaipal/self-abstracting-networks/commit/16ad69424f8a8ab23827210c34f19a3b7f716d8f) was frozen before 2,368 further ISCA scenarios. At 0.55 in independent noise the final challenge recovered 119/128 site effects, 128/128 detector effects and 119/128 joint effects. Site-only and joint response gains came from the same 42 newly recovered seeds. On the site-only task the exact paired two-sided sign probability for 42 gains and zero losses is 2⁻⁴¹ under independent, equiprobable directions of discordance. Noise replicates do not constitute new physical deployments.

On the 30 requested misses the average improvement over the prior predictor was 2.68 percentage points of the common model's test MSE. Over all 8,224 scenarios no previously correct label was lost and no recorded test MSE increased relative to the matched rule. Some predictions still underperform the common model. Accuracy under persistent noise did not improve. **Weak effects at the short site remain unresolved.**

**False assignments.** The previous 960 common controls, 2,496 first new common controls and 1,536 final common controls produced one error in total per method. Both assigned a detector contribution in FRME under strong persistence (AR coefficient 0.97, seed 164049). The error worsened test MSE by 0.19% versus the common model. No absent component was added on 2,176 single-effect trials. In the first 5,856 scenarios, allowing the looser time cutoff alone introduced one additional rotated-null error, while the balanced grouping alone with the cost check introduced two. The combined checks introduced neither. [Ablations](scores.tsv) retain both errors and the other negative results.

## Real measurements

[Field rerun](observed.json) · [Final decisions](audit.json) · [Transfer data](../../results.json) · [Replacement test](../../followup.json)

FRME, GALL2 and ISCA all remained unresolved with concurrent temperature, earlier temperature and humidity-corrected radon. All nine unseen-assignment comparisons and the replacement-detector outputs matched their frozen records. The measured ISCA site contrast changed sign during confirmation, failed the cost test (−4.71 bits) and failed even the stratified test (p = 0.02384). Strong residual dependence was also present. GALL2 retained 71.1% of site information with the original grouping, so its prior result stands. No field thresholds were retuned.

**Goal.** Distinguish station-linked from counter-linked temperature responses. **Where I stopped.** The real deployments confound time, calibration and location. These data describe changing radon concentration and cannot assign the earlier sealed C-14 effect. **Clues.** The weakest schedule offers few independent temperature changes. **Likely unlock.** Repeat the crossings across periods with adequate covariate variation. **Smallest discriminating experiment.** Observe the fourth pairing, repeat the complete set in a different order and reserve a full repetition to challenge additivity. A calibrated reference is required to allocate a common response.

## Verification and reproduction

[Leakage check](../verify.py) · [Grouping checks](check.py) · [Noise order](order.json) · [Trial audit](audit.py)

The corrected leakage check passed all 54 replays and separated the four decision labels and evidence from the two outcome-dependent scores. Its 37 sign-tail checks and 24 sets of invariants also passed. All seven prior numerical digests stayed unchanged. An early benchmark version generated the Gaussian common controls in assignment order. Restoring chronological order for the paired controls changed 128 sets of ISCA diagnostics, with zero changes in decisions or forecast scores across the 5,856 rerun scenarios. The independent stress generators use their original order. Direct checks verified 384 paired controls and 3,072 stress controls.

The added tests check relabeling, input support, reversal of the two index roles, holdout perturbations, deterministic simulation and group arithmetic. The audit independently recomputes the final API on every disagreement between variants plus one unchanged example per site. It verifies nine real decisions. Training splits are chronological within deployments. The records share apparatus and periods, so the generalization claim concerns new noise on known schedules.

Run `nohup bash replay.sh > replay.log 2>&1` from this folder, using the [parent software versions](../README.md). The [runner](replay.sh) reuses hash-pinned dependencies and [IRON v1](https://doi.org/10.6084/m9.figshare.27292554.v1) by Piersanti et al. ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Use `--check-only` to start from the four committed trial tables and regenerate the summaries, checks and real comparisons. See [checksums](CHECKSUMS), [FRME](FRME.tsv), [GALL2](GALL2.tsv), [ISCA](ISCA.tsv) and [final challenge](challenge.tsv). Inputs and seed ranges are specified in the plans above. Floating-point hashes can vary by platform.

The [pilot replay](explore.py) regenerates the exploratory comparison directly from the verified inputs. The check-only runner reproduced the numerical summaries and physical comparisons from the four raw trial files. All 11 digests matched. The corrected simulation and the final challenge were run separately before this check.
