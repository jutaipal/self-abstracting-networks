# When is a poor standalone decision useful?

27 December 2026 · Exploratory diagnostic on the [midstream simulation](README.md)

Judge an intermediate signal by what it adds to the other evidence available at decision time. Judge the final system by its held-out predictions, rare mechanism recovery and costs. A permissive detector can be useful for finding candidates and a selective one for confirming them. Neither should automatically veto the other. Combining two thresholds on one score can only recover some of the information lost by thresholding. Their agreement is not independent evidence.

## Method

The target is whether a world contains the weak signed interaction (magnitude 0.5) or lacks it. This is a binary detection task. It does not score localisation, magnitude or prediction on individual edges. Earlier RMSEs measured a different quantity.

The [code](evidence.py) replays the original permissive, strict and residual SVD decisions across the 24 archived weak/null pairs before generating fresh worlds. Within each seed, noise, background, source templates and masks are shared between weak and null runs. The weak interaction alone changes. The trained rank-two model at step 178 sees 512 pairs. The 192 confirmation pairs provide the signed, normalised projection of its residual onto the winning source template or the leading residual SVD direction, each chosen using training pairs alone. The 320 original test labels are masked. The training score is the winning Gaussian evidence estimate among 16 templates, with the same nuisance fit and selection biases as the original pilot. It is an input to calibration, not a formal Bayes factor.

Calibration used 256 world pairs (77101–77356). The evaluation used 512 new pairs (77357–77868). Both members of each pair stay together. The simulated task has balanced classes. Binary and three-level decisions use add-one probability smoothing. Continuous combinations use logistic regression with standardisation fitted on calibration worlds and a fixed L2 penalty. All scores use the same simulation budget. SVD adds computation. Each comparison reuses the same test pairs.

## What the two thresholds mean

| Confirmation outcome | Weak worlds | Null worlds | Weak/null likelihood ratio |
|---|---:|---:|---:|
| Neither passes | 40 | 241 | 0.166 |
| Only permissive passes | 169 | 261 | 0.648 |
| Both pass | 303 | 10 | 30.3 |

The permissive detector has a 52.9% false-positive rate and misses 7.8% of weak cases. The strict detector has a 2.0% false-positive rate and misses 40.8%. Since the decisions are nested, OR and AND reproduce the two endpoints. A permissive-only result is about four times as supportive of a mechanism as two rejections, yet lowers the odds relative to the starting odds. A useful distinction can be lost in either binary decision.

## Held-out log loss

Lower is better. A 50% forecast costs one bit per case here. Differences measure predictive gains of these fitted models, not exact conditional mutual information.

| Evidence | Bits per case |
|---|---:|
| Permissive alone | .850 |
| Strict alone | .672 |
| Both thresholds as three outcomes | .636 |
| Continuous template confirmation | .594 |
| Residual SVD confirmation alone | .985 |
| Template and SVD confirmation | .561 |
| Training score alone | .453 |
| Training score and template confirmation | .361 |
| All three scores | .346 |

The three-level outcome saved .036 bits versus strict alone (95% paired interval .014 to .058). Retaining the continuous score saved another .042 (.018 to .066). Training plus template confirmation saved .093 (.065 to .120) compared with training alone. Residual SVD added .033 (.015 to .050) to template confirmation alone, but only .014 (−.001 to .029) once training evidence was included. Its incremental value in the stronger combination remains uncertain. Intervals use 5,000 paired test-seed bootstrap resamples, conditional on the fitted calibrators, without multiplicity correction.

## Implications and limits

The high-level criterion is net predictive utility for the intended population and decision. Local error targets are replaceable tactics. Preserve scores where possible, learn how to combine them on separate data and let the cost of a miss or false alarm determine the action. Evaluate any proposed veto against the information available before the veto, including a simple recalibration baseline.

These simulations supply an informative, aligned source library and labelled worlds for calibration. Balanced detection does not establish precision in rare populations. For example, if the likelihood ratio of 30.3 transported unchanged to a population with 1% prevalence, even the strongest binary outcome would imply only about 23% probability. The number of nulls passing both checks was small. Testing transfer to new template families, actual signed predictions, the PWM500 benchmark and error costs at realistic prevalence remains open. No change to the main scoreboard.

From this directory with Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0, the following regenerates [raw scores](evidence.tsv) and prints the comparisons. Three fresh pairs were replayed to stored precision.
 
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nohup python evidence.py > evidence.log 2>&1
```
