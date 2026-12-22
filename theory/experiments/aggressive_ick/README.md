# Aggressive abstraction and evidence-gated ick: exploratory pilot (2026-12-22)

## Why this experiment exists

Explore broad initial pooling followed by counterexample-triggered *chip/split* operations, rather than assuming that every large prediction error requires a new mechanism. Follow the [reasoning_helper](https://github.com/jutaipal/reasoning_helper) principle: **high-recall proposal; strict independent verification; preserve unresolved proposals**. Build on [RECURSIVE_ICK.md](../../RECURSIVE_ICK.md), especially its distinction between conditional contrasts and context-independent truth.

**Scope:** known feature IDs with Gaussian sufficient-statistic observations, not neural network graph surgery or actual expression data.

## Reproduce

From this directory, with NumPy and SciPy installed:

```bash
nohup python pilot.py > run.log 2>&1 &
```

The script writes `results.json` and prints a compact summary. Seeds 51000–51099, 40 features, effective per-feature sample sizes between 8 and 960 (120:1), three independently sampled evidence arrays. One negative-control scenario deliberately violates independence. Exact same-seed rerun is asserted. `results.tsv` contains the executed aggregate output (rounded).

## Design

- **Initial general rule:** every feature shares a fitted coefficient.
- **Exploration:** order features by the discovery estimate, propose all contiguous binary cuts. `standard` nominates the most statistically extreme discovery contrast; `ick_first` nominates the largest unstandardized discrepancy; `ick_guarded` explores every candidate and ranks independently confirmed candidates by confirmation-set estimated loss reduction.
- **Verification:** split only when a separately sampled confirmation contrast exceeds a two-sided Gaussian family-wise bound `alpha/(40*40)`. With at most 40² tested nodes/cuts per run, this is a conservative union bound given independent, correctly calibrated confirmation noise. The searched candidate order comes only from discovery. Fit active coefficients on a **third** sample, not the confirmation sample.
- **Baselines:** one frozen coefficient; all features independently fitted; single strongest statistical discovery cut (`standard`); single most dramatic effect cut (`ick_first`).
- **Metrics:** unweighted mean squared error against planted effects; rare-feature mean squared error (last ten features); proportion of features with absolute estimation error exceeding 1; total accepted splits. Counts of proposed candidates are distinct from accepted claims.

## Main results (100 seeds)

| Scenario | Standard MSE | Ick-first MSE | Gated ick MSE | Interpretation |
|---|---:|---:|---:|---|
| Shared rule plus exceptions | 0.01257 | 0.03867 | **0.00633** | Searching and independently testing alternatives helps |
| Rare exceptions | **0.02760** | 0.02850 | 0.03082 | No gain; independent fitting scores 0.02581 |
| Continuous effects | 0.04329 | 0.21334 | **0.03888** | Single spectacular anomaly is an unreliable split |
| Pure noise | 0.00012 | 0.00012 | 0.00012 | No splits across 100 runs |
| Discovery-only extreme spike | 0.00012 | 0.00012 | 0.00012 | Unreplicated extreme does not cause surgery |
| Correlated batch artefact (no truth) | 0.00289 | 0.00791 | 0.00289 | All splitting approaches wrongly accept artefact |

Under correlated batch artefacts, gated ick accepts **one false split per seed on average**: the confirmation gate is not independent because discovery and confirmation share a technical bias. The third unbiased fitting set limits predictive harm, but does **not** make the false structural conclusion valid. This negative control is essential.

For the shared-rule scenario, gated ick reduces mean catastrophic-estimation frequency from 0.0048 to 0.0033, but under rare exceptions it increases that frequency from 0.0120 to 0.0130. Therefore do not claim a general reduction in catastrophic failure.

## Limitations and falsification priorities

1. This compares **candidate policies**, not isolated effects of aggressive abstraction or ick. Gated ick changes both the number of candidates evaluated and confirmation-based selection; match budgets and ablate these independently.
2. The simulation gives the learner **true feature identities** and Gaussian independent noise with known variance; actual networks must discover the contexts and estimate uncertainty. A large per-example residual may come from heavy-tailed noise, corrupted labels, unseen combinations, or model misspecification.
3. A repeated effect can still be a **systematic artefact**. Verify on independent experimental origins, preferably different batches/families, and use cluster/block permutations when independence fails.
4. The 40² correction is intentionally conservative for this finite fixed test family, and calibration relies on the stated Gaussian model. Adaptive repeated searches, reused evidence, correlated noise and an estimated nuisance model need revised guarantees.
5. Independent fitting beats all tested splitters in the rare-exception scenario. Report this negative result rather than implying universal superiority.
6. Distinguish *proposed*, *verified within scope*, *contradicted*, and *unresolved* candidate states, as in reasoning_helper. An unresolved hypothesis must not automatically become a prediction-changing edit.
7. Next: on raw held-out examples, estimate robust noise scale, use block-wise replicated residual signatures, validate counterfactual intervention effects, then compare chip, split, and shatter on real sequence patterns and strong continuous-shrinkage baselines.

No changes to `main`; this branch derives from `formal-fog-theory`.