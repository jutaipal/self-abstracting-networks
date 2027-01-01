# The supplied dictionary helped, the hybrid did not beat it

[Locked specification](PWM_PROTOCOL.md) · [Means](results/pwm.summary.tsv) · [Paired contrasts](results/pwm.paired.tsv) · [Raw scores and choices](results/pwm.raw.tar.gz) · [Costs](results/pwm.cost.tsv)

Ten independently generated PWM500 panels used the upstream pairs simulation with real matrices and synthetic outcomes. The learner had 6,144 training and 2,048 confirmation rows at the larger budget. Each panel is the resampling unit. The CNN had no supplied matrices. Every method with a prior had a privileged copy of the simulator's dictionary including 128 decoys. This is a limited CPU baseline study with shared motif families across splits. It cannot establish transfer to new families, calibration of single-base effects, or performance on cell measurements.

## Locked questions

Hybrid minus CNN gave **−32.85 clean MSE** (paired 95% bootstrap interval −57.10 to −11.03) and **−3.23 percentage points of rare weak recovery** (−5.75 to −1.13). The joint objective failed. The hybrid changed predictions on five panels and tied the CNN exactly on the other five. The intervals resample only ten panels and should be interpreted cautiously.

| Method | Clean MSE | Noisy R² | High / low MSE | Catastrophes | Severity | Rare recovered | Rare signed | Decoy specificity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Constant | 217.80 | −.0004 | 1778 / 9.1 | 11.9% | 52.0 | 0% | 0% | 100% |
| CNN | 270.56 | −.2087 | 1579 / 96.7 | 52.6% | 24.0 | 12.0% | 35.9% | 5.5% |
| Tuned ridge | 185.15 | .1659 | 1356 / 30.0 | 22.3% | 31.2 | 9.3% | 28.8% | 18.6% |
| Selected single model | 171.49 | .2242 | 1245 / 29.8 | 18.2% | 34.6 | 2.7% | 9.0% | 73.2% |
| Prior alone with admission | **170.88** | .2277 | 1226 / 31.5 | 18.3% | 34.4 | 5.1% | 15.1% | 58.6% |
| Hybrid stack | 171.06 | .2266 | 1241 / 29.7 | 18.2% | 34.4 | 5.0% | 15.5% | 54.2% |
| Hybrid with admission | 237.71 | −.0244 | 1437 / 78.2 | 37.2% | 29.2 | 8.8% | 27.3% | 31.5% |

The hybrid with admission lost to the prior with admission by **66.83 MSE** (26.13 to 113.46) and to ordinary stacking by 66.65 (25.83 to 113.28). Removing its permutation veto gave 171.09. At 1,536 training plus 512 confirmation, the ordering was similar. The CNN, hybrid with admission and prior with admission had errors 371.92, 320.20 and 178.43.

## What failed and why it matters

1. **A veto can preserve a bad incumbent.** With broken training and confirmation associations, the hybrid made zero changes and the prior changed once in ten panels. With shuffled dictionary columns and real labels they changed zero and four times respectively at the large budget. Column shuffling can retain information. The maximum permutation test compares association against a shuffled response. Shrinking an overfit CNN toward a constant can improve risk even under response independence. It is a mistake to require evidence of association before permitting protective shrinkage. No general error guarantee follows from the label count here.
2. **The bare recovery rate rewards large noisy responses.** On the same held-out probes, the CNN passed the rare threshold on 12.03% with signal and 12.33% after shuffling training and confirmation labels. The rate has a substantial chance component. All-weak recovery requiring a predicted norm above the 95th percentile of the calibration decoys was only 0.16% and 0.18% respectively. The corresponding held-out decoy exceedance rates were 5.78% and 3.59%. These last two rates use a norm threshold alone, so are not estimates of false recovery at the joint criterion.
3. **Average prediction hides the tail.** The zero-change predictor's rare squared effect error was 0.686 versus 2.215 for CNN, 2.462 for admitted hybrid and 2.263 for admitted prior. The prior reduced the severity of catastrophes versus constant but increased their rate. A lower pooled error did not establish calibrated weak effects.

Use the constant or an independently shrunk model as fallback in a new study. Distinguish testing whether a predictor is useful from testing whether its removal reduces loss. Evaluate paired changes relative to zero, beside signed recovery at matched decoy response rates, on fresh panels. These are follow-up hypotheses.

## Reproduction

Mean wall time per panel was 194.5 s including both budgets and null refits, 49.8 s for the large real-label CNN and 35.1 s for the true-bank scan shared across arms. Mean worker peak RSS was 1.30 GiB. The [timing archive](results/pwm.time.tar.gz) is separate from deterministic reports. Raw JSONs contain input and network digests, losses, candidate rankings and all selected weights. Predictions are reproducible from source. The archive omits full arrays. The runner rejects full-row overlap including reverse complements. The input-perturbation test checks one finite example for changes to fitted weights and selection. Common motif origins remain an explicit limitation.
