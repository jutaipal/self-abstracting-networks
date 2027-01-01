# PWM500 • discovery, admission and fallback

[Protocol](PROTOCOL.md) frozen before evaluation. [Prior experiment](../replicated_injection/PWM_RESULTS.md). The previous hybrid lost to its prior and the raw rare-hit count rewarded shuffled labels. Here all 16 fresh panels beat the original prior on pooled error. **The better prior explains the improvement. No method qualifies for a rare-recovery claim.**

## Discovery and prediction

Train candidates on 6,144 simulations per panel. Keep all eight outputs together. The original competitive library and the 12-epoch CPU convolutional network (CNN) are unchanged. The new library pools evidence across orientations and offsets within known 16-position blocks, normalises competing alternatives and aggregates across blocks. This is privileged knowledge of the simulator. The network sees the original inputs, the libraries see supplied motif matrices. There is no blind discovery claim.

The first 1,024 validation rows fit the blend and a separate original-prior fallback, which can itself revert to the training mean. The last 1,024 evaluate a fixed proposal against that fallback using a one-sided 95% paired gain bound and an overall association veto with 199 permutations. A rejected proposal returns the fallback exactly. The old prior and old stack baselines use all 2,048 validation rows. Test and paired probes are scored after freezing. Clean MSE uses the noiseless test expectation on 4,096 fresh inputs. Each panel is one replicate.

| Method | Clean MSE ↓ | Noisy R² | Rare skill ↑ | Signed sensitivity | Specificity | Catastrophes |
|---|---:|---:|---:|---:|---:|---:|
| Training mean | 286.90 | −0.0004 | 0 | 0% | 100% | 13.18% |
| CNN | 373.99 | −0.295 | −2.808 | 40.64% | 6.93% | 55.30% |
| Original admitted prior | 229.48 | 0.196 | −1.709 | 14.34% | 55.91% | 19.08% |
| Fallback | 229.91 | 0.194 | −1.805 | 14.62% | 56.54% | 19.30% |
| New bank alone, no second gate | 193.00 | 0.318 | −1.166 | 16.66% | 59.67% | 17.56% |
| Matched prior without CNN | 193.12 | 0.318 | −1.239 | 18.06% | 56.35% | 17.74% |
| Hybrid | 193.22 | 0.317 | −1.240 | 18.44% | 55.62% | 17.76% |

- Hybrid minus original prior was −36.26 MSE, 95% paired bootstrap interval [−49.26, −24.77], 16/16 wins. Hybrid minus matched prior was +0.104 [−0.008, +0.313], two wins, five losses and nine ties. The CNN received average weight 0.012. The second claim failed.
- Both new libraries were admitted on all 16 signal panels. Consequently the hybrid tied its ungated counterpart. The gate also admitted the hybrid on 1/16 label permutations and 2/16 independent noise fits. It is an empirical screen with imperfect null protection. Its association veto tests the entire prediction. It cannot certify an individual feature.
- High-magnitude rows (maximum absolute clean output at least 10) improved from 1648.76 to 1346.97 MSE. Other rows worsened from 35.55 to 36.97. Catastrophes have any absolute error above 10. Mean maximum absolute error conditional on a catastrophe fell from 35.15 to 33.98. The mean predictor had fewer catastrophes with much larger conditional severity (49.63).

## Rare recovery and garbage in, garbage out

For each of 628 entries use 16 paired backgrounds. For rare weak entries (simulator class 1 and rate below 1/628) let t and d contain all eight true and predicted mean effects. The score is

    S = 1 − ||t − d||² / ||t||² = (2⟨t,d⟩ − ||d||²) / ||t||².

Zero prediction gives zero. A negative score means the predictions increased squared error. Conditional on d and fixed nonzero truth energy, a sign-symmetric truth gives expected S = −||d||²/||t||². This expectation is conditional and does not forbid finite-sample fluctuations. The new score is never clipped. It weights larger rare effects more heavily. [Six unit tests](tests.txt) include a null with chance hits, exact rollback and test-input isolation.

The old CNN hit metric was 12.75% with real labels and 12.20% after refitting with shuffled labels. Its apparent advantage was 0.55 percentage points [−0.44, 1.57]. The hybrid earned skill −1.240 [−2.009, −0.652], against −0.00059 after shuffling and +0.000023 on noise (lower limit zero). No arm passed both positive-skill and positive-gain tests with clean controls. The hybrid's absolute rare MSE was 1.549 versus 0.692 for the zero-effect reference.

The secondary two-half hit audit subtracts the exact average over sign flips, requires a magnitude above the calibration-decoy cutoff and checks a disjoint group of decoys. Hybrid excess hits were 0.48 percentage points. This does not override a failed skill test. The table's legacy signed endpoint requires a correctly oriented response at least one quarter as large for truth channels above 0.5 in magnitude. Specificity is the fraction of decoy effect norms at most 0.5. Full definitions are in [the inherited evaluator](../replicated_injection/pwm_trial.py) and [the new audit](skill.py).

## Reproduction

Seeds 864101–864116. Pilot 864000 excluded. Bootstrap seed 7113, 10,000 paired draws. Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and PyTorch 2.6.0 CPU. Starting at the repository root with these dependencies installed, use new output paths.

```bash
nohup bash benchmarks/pwm500_admission/run.sh "$PWD/.cache/injection" "$PWD/.cache/pwm_new" 4 >pwm.log 2>&1
nohup python benchmarks/pwm500_admission/report.py .cache/pwm_new .cache/pwm_summary >summary.log 2>&1
```

The four-worker panel run took 26 min 20 s on shared CPU. Mean elapsed time per panel including controls was 378.5 s with mean peak memory 1.23 GiB. An independent rerun of seed 864101 matched its scores and JSON. Rebuilding from [raw scores and decisions](results/scores.tar.gz) and [timings](results/times.tar.gz) reproduced every output byte. To skip training, extract both into the same fresh directory and substitute it as the first report argument. The report checks all 576 rows and verifies both prediction and intervention hashes for every switch. [Means](results/means.tsv) · [Paired contrasts](results/paired.tsv) · [Rare tests](results/rare.tsv) · [Switches](results/decisions.tsv) · [Time and memory](results/cost.tsv).

**Goal** — improve recovery while preserving prediction. **Where I stopped** — this synthetic IID benchmark checks duplicates and reverse complements but reuses motif families and the same simulator. Feature retention over training, one-base effects, new families, experimental transport and GAME remain open. **Clues toward a solution** — knowledge of the block geometry drives the pooled gain while decoy responses and absolute rare error remain high. **Likely unlock** — separate reliability for each local effect from whole-output accuracy. **Smallest discriminating experiment** — freeze the new prior and ablate the known boundaries on fresh panels with the same controls. Require a positive held-out skill gain over zero before considering any new rare-effect claim.
