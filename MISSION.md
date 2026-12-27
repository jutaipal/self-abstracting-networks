# Commander's Intent (*Auftragstaktik*)

> **Predict accurately, including when mechanisms are rare, and measure what it costs to learn them.**
> Follow Helmuth von Moltke's principle of mission command (*Auftragstaktik*): this document specifies the **objective**, the **scoreboard**, and the **inviolable scientific constraints**. Every algorithm, representation, and prototype in this repository is expendable.

---

## 1. Ultimate Objective

Turn biology into a **quantitative, predictive hard science**—one in which biological outcomes and regulatory states can be predicted accurately from sequence, structure, and quantitative measurements rather than described retroactively through low-information verbal concepts.

Within this repository, that mission reduces to a concrete machine-learning and statistical-modelling target:
- **Beat strong end-to-end baselines** on out-of-sample sequence-to-expression prediction, 1-bp variant-effect prediction (VEP) calibration, rare/weak mechanism recovery, and sample efficiency.
- **Solve the prior-integration problem:** demonstrate architectures and training methods that genuinely combine high-information in vitro biophysical priors (such as TF–DNA binding energies and 3D steric geometry from [`jutaipal/TFin3D`](https://github.com/jutaipal/TFin3D)) with holistic cell-based measurements without rigidly handicapping the learner.

For the theoretical foundation behind wide predictive modelling versus narrow concept-extraction, see [`jutaipal/reasoning_helper/THEORY_OF_EXPERIMENTAL_SCIENCE.md`](https://github.com/jutaipal/reasoning_helper/blob/main/THEORY_OF_EXPERIMENTAL_SCIENCE.md).

### What counts as progress

A model can improve average prediction while losing rare mechanisms. State which outcome matters for the application before comparing methods. Report the trade-off. In particular, distinguish three claims.

- **Useful predictor.** Does it improve independent prediction or calibrated perturbation effects? A supplied feature bank or an ensemble can win here.
- **Better learning.** Can it discover, quantify and retain weak effects, reject noise or reach a fixed target with less data or computation? Distinguish supplied, withheld and newly discovered features. Show the error on nulls as well as the recovery rate.
- **Evidence for self-abstraction.** Did revising an existing representation cause the gain? Compare with the same learner without revision, with comparable search, width, information and compute. Track what was learned, lost and restored. A gain from more training, a better prior or a different optimiser is useful even if attribution remains open.

These are separate outcomes. No method needs to win them all to merit investigation. A counterexample, a corrected test or a useful limit can advance understanding without changing any model score.

### Responsibilities across repositories

The learning question belongs here. [TFin3D](https://github.com/jutaipal/TFin3D) tests physical predictions against independent structures and measurements. [motifscan](https://github.com/jutaipal/motifscan) supplies discovery and scoring tools. [motifteach](https://github.com/jutaipal/motifteach) tests how to use supplied motifs. [genint](https://github.com/jutaipal/genint) supplies synthetic controls. [reasoning_helper](https://github.com/jutaipal/reasoning_helper) suggests checks for invalid conclusions. A simulator that shares the predictor’s assumptions tests consistency. Claim transfer only with independent evidence. These are current roles, open to revision.

### Theory and practice together
**Principled solutions push through the fog of war.** Pure theory without empirical testing drifts into over-abstraction; pure hacking without theory overfits the leaderboard and stalls on rare, masked, or out-of-distribution mechanisms. Combine mathematical and biophysical principles (identifiability, reachability, orthogonality, compressibility $k < X$) with ruthless empirical evaluation—keeping every principle that improves prediction and discarding any that does not.

---

## 2. Nothing Is Sacred (Explicit Authorisation to Future Models)

All current methods in this repository—including **self-abstraction, Hasse lattices, wake–sleep, wormholes, discrete graph rewrites, feature-first learning, and every existing prototype**—are **replaceable working hypotheses**, not requirements.

If you are a human researcher or a next-generation AI model:
- You are **explicitly authorised—and expected—to discard, replace, or bypass** any current architecture, loss function, or structural edit rule during exploration. Require a fair comparison before claiming a gain or promoting a replacement. The freedom to challenge earlier work includes its assumptions, benchmarks, summaries and these instructions about tactics.
- Treat a negative result as evidence about the implementation and conditions tested. Reopen it when a changed assumption, stronger control, implementation defect or new prediction could change the conclusion. State what would discriminate between explanations.
- Use [RESEARCH_SUMMARY.md](RESEARCH_SUMMARY.md) as a historical index (for example: naive Hasse traversal did not consistently beat random restarts; historical-median Jacobian sketches did not beat fixed factorisation), so you do not waste compute repeating failed paths.

---

## 3. Victory Criteria (The Scoreboard)

[LEADERBOARD.tsv](LEADERBOARD.tsv) records comparisons at particular versions. Lock the endpoint, evaluation unit, splits and budget for a comparison. If a test proves misleading, preserve the old result, demonstrate the failure, version the replacement and rerun the affected baselines. Treat a replacement designed after inspecting test results as exploratory until checked on fresh independent data. Do not silently change a target or select a winner on the test set.

See the [Rung 1 audit](benchmarks/algo_eval_ic50/audit_nulls/README.md) for an example. Evaluate the relevant objectives for each claim.

1. **Out-of-sample predictive accuracy:** Lower error / higher correlation on held-out, homology-clean sequences and unseen combinatorial contexts.
2. **1-bp Variant-Effect Prediction (VEP) & calibration:** Accurate local variant effects without flank clutter or aggregate-vs-local cancellation (GAME-compatible where applicable).
3. **Rare and weak mechanism recovery:** High signed sensitivity and specificity on long-tailed, rare, or masked mechanisms—not just dominant motifs.
4. **Sample and cycle efficiency:** Reach prespecified prediction and recovery targets with fewer examples, fewer experimental cycles, and quantified wall-clock / memory cost.

---

## 4. Inviolable Constraints (Rules of War, Not Tactics)

Everything about *how* you solve the problem is free. Only these scientific integrity constraints are fixed:

1. **Zero data leakage:** Strict independence between discovery, validation/selection, and test splits, including homology filtering on biological sequences. Never select hyperparameters or models on test outcomes.
2. **No proxy gaming:** Report overall error alongside relevant rare-mechanism, 1-bp VEP, catastrophic error and resource metrics. Identify unmeasured objectives. Compare against strong relevant alternatives and oracle controls where available. State explicitly what prior information each method sees.
3. **Full reproducibility and provenance:** Commit code, seeds, raw numerical outputs, negative results, and verbatim prompts per [AGENTS.md](AGENTS.md). Keep scientific scope strictly to computational modelling and understanding of biological data.
