# Research Mission & Scientific Constraints

> **Nothing is sacred except predictive performance.**
> This document specifies the **objective**, the **scoreboard**, and the **fixed scientific constraints**. Every algorithm, representation, and prototype in this repository is a replaceable working hypothesis.

---

## 1. Ultimate Objective

Turn biology into a **quantitative, predictive hard science**—one in which biological outcomes and regulatory states can be predicted accurately from sequence, structure, and quantitative measurements rather than described retroactively through low-information verbal concepts.

Within this repository, that mission reduces to a concrete machine-learning and statistical-modelling target:
- **Beat strong end-to-end baselines** on out-of-sample sequence-to-expression prediction, 1-bp variant-effect prediction (VEP) calibration, rare/weak mechanism recovery, and sample efficiency.
- **Solve the prior-integration problem:** demonstrate architectures and training methods that genuinely combine high-information in vitro biophysical priors (such as TF–DNA binding energies and 3D steric geometry from [`jutaipal/TFin3D`](https://github.com/jutaipal/TFin3D)) with holistic cell-based measurements without rigidly handicapping the learner.

For the theoretical foundation behind wide predictive modelling versus narrow concept-extraction, see [`jutaipal/reasoning_helper/THEORY_OF_EXPERIMENTAL_SCIENCE.md`](https://github.com/jutaipal/reasoning_helper/blob/main/THEORY_OF_EXPERIMENTAL_SCIENCE.md).

### Theory and practice together
**Principled solutions resolve ambiguity and sparse-signal masking.** Pure theory without empirical testing drifts into over-abstraction; pure hacking without theory overfits the leaderboard and stalls on rare, masked, or out-of-distribution mechanisms. Combine mathematical and biophysical principles (identifiability, reachability, orthogonality, compressibility $k < X$) with rigorous empirical evaluation—keeping every principle that improves prediction and discarding any that does not.

---

## 2. Nothing Is Sacred (Explicit Authorisation to Future Models)

All current methods in this repository—including **self-abstraction, Hasse lattices, wake–sleep, wormholes, discrete graph rewrites, feature-first learning, and every existing prototype**—are **replaceable working hypotheses**, not requirements.

If you are a human researcher or a next-generation AI model:
- You are **explicitly authorised—and expected—to discard, replace, or bypass** any current architecture, loss function, or structural edit rule if an alternative wins cleanly on the locked scoreboard.
- Do not preserve an elegant idea that loses on out-of-sample predictive accuracy, VEP calibration, or rare-mechanism recovery.
- Read [RESEARCH_SUMMARY.md](RESEARCH_SUMMARY.md) first as a **map of the terrain and known dead ends** (for example: naive Hasse traversal did not consistently beat random restarts; historical-median Jacobian sketches did not beat fixed factorisation), so you do not waste compute repeating failed paths.

---

## 3. Target Criteria (The Scoreboard)

A method advances the mission only when it improves on [LEADERBOARD.tsv](LEADERBOARD.tsv) across matched data, priors, and budgets:

1. **Out-of-sample predictive accuracy:** Lower error / higher correlation on held-out, homology-clean sequences and unseen combinatorial contexts.
2. **1-bp Variant-Effect Prediction (VEP) & calibration:** Accurate local variant effects without flank clutter or aggregate-vs-local cancellation (GAME-compatible where applicable).
3. **Rare and weak mechanism recovery:** High signed sensitivity and specificity on long-tailed, rare, or masked mechanisms—not just dominant motifs.
4. **Sample and cycle efficiency:** Reach prespecified prediction and recovery targets with fewer examples, fewer experimental cycles, and quantified wall-clock / memory cost.

---

## 4. Fixed Scientific Constraints (Protocol, Not Method)

Everything about *how* you solve the problem is free. Only these scientific integrity constraints are fixed:

1. **Zero data leakage:** Strict independence between discovery, validation/selection, and test splits, including homology filtering on biological sequences. Never select hyperparameters or models on test outcomes.
2. **No proxy gaming:** Report overall error alongside rare-mechanism recall, 1-bp VEP calibration, catastrophic error rate, and matched baseline comparisons (strong ridge/sparse, tuned CNNs, and oracle controls). State explicitly what prior information each method sees.
3. **Full reproducibility and provenance:** Commit code, seeds, raw numerical outputs, negative results, and verbatim prompts per [AGENTS.md](AGENTS.md). Keep scientific scope strictly to computational modelling and understanding of biological data.

## Graph language research

[math-graph-rank-splits](benchmarks/polynomial_graph/README.md) tests exact polynomial compilation, reusable definitions and continuous search prices in an optional H-ASA worker. Its [frontier index](benchmarks/polynomial_graph/README.md#frontier-and-next-discriminating-test) connects the related graph-language and finite projection branches. This compiler benchmark measures description length at fixed function identity. Predictive research on incomplete measurements remains separate.

## urHASA branch objective

[Fixed graph and one-example transfer](benchmarks/urhasa/loop/README.md) connects numerical composition, writer compilation, gradient training and independent noise estimates. Reuse resolves one unknown sign from one clean label. Two possible rules and two signs require a second informative question. Compare next against direct extraction under changes in prior reliability.

[Primitive induction](benchmarks/urhasa/induction/README.md) recovers digit transitions, comparison and role exchange from opaque answers. The next test is whether active observation can identify the same operations from sparse evidence when no query exposes a complete register.

[Quantity and operation](benchmarks/urhasa/quantity/README.md) tests whether anonymous strings reveal distinct evidence and action rules. A signed sum with either local composition or the writer passed the unseen reversal test. Remove exact matched edits next and check how much evidence is needed to identify the operation.

[Incomplete evidence](benchmarks/urhasa/noise/README.md) adds a worst-case test. Maximise coverage of a fixed expression catalogue under bounded observation corruption, translation error and acquisition cost. Verify every feasible branch against an independent oracle and expose failures when the assumed noise bound is wrong.

Test whether an outer writer can learn translations between supplied descriptions, compress its own rules and reuse those abstractions under fixed search limits. Preserve the original rules, check every emitted result and record abstentions. Compare against native search with the same attempt allowance. The [compiler pilot](benchmarks/urhasa/README.md) measures coverage, size and work separately. Predictive transfer to the main scoreboard remains open.

[Correspondence theory](benchmarks/urhasa/theory/README.md) extends the branch objective to retaining uniformly identified operations when some primitive translations remain ambiguous. Test correct coverage and wrong emissions independently of symbol recovery.

[Finite discovery](benchmarks/urhasa/discovery/README.md) now reports correct coverage, abstention and table work under hidden correspondences. The next test is to preserve those exact decisions with fewer explicit maps.

[One example and a new operation](benchmarks/urhasa/compose_one/README.md) tests identification of a callable composition from one scalar response without hints about the operands. Measure unique recovery separately from guesses. Test alternative grammars and false uniqueness before transferring a learned operation.

[Learning the composition rules](benchmarks/urhasa/grammar_one/README.md) tests grammar transfer from short calculations to unseen chains and forks. Separate the ability to infer local substitutions from the assumption that substitutions in different branches are independent.

[One controlled branch experiment](benchmarks/urhasa/grammar_one/branch/README.md) separates testing a shared grammar rule from testing every local permission. Measure how much the intervention changes identification of a new computation.

[Shared composition rules](benchmarks/urhasa/grammar_one/sharing/README.md) tests whether short calculations and controlled measurements can identify which operations change together. Track the setup cost and subsequent cost of a fresh state separately.

[Sharing from incomplete data](benchmarks/urhasa/grammar_one/incomplete/README.md) distinguishes the cost of learning a compact implication, certifying a full response catalogue and testing a four-operation exception directly.

[Open pair evidence](benchmarks/urhasa/grammar_one/exceptions/README.md) separates learning without a complete pair from certifying a rule. Distinguish a disputed type that never appears from a measured result outside the family.

[Paired removal experiments](benchmarks/urhasa/grammar_one/paired/README.md) test when a second measurement context reveals an apparent change in a sharing rule and when its history is unidentifiable.

[Finding a revealing intervention](benchmarks/urhasa/grammar_one/intervene/README.md) tests whether visible errors can guide experiments on hidden errors, including cases where no available intervention can work.

[Experimental insufficiency](benchmarks/urhasa/grammar_one/boundary/README.md) checks for indistinguishable histories before selecting a new joint intervention. It separates conditional detection from the need for prior evidence.
