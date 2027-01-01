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

Test whether an outer writer can learn translations between supplied descriptions, compress its own rules and reuse those abstractions under fixed search limits. Preserve the original rules, check every emitted result and record abstentions. Compare against native search with the same attempt allowance. The [compiler pilot](benchmarks/urhasa/README.md) measures coverage, size and work separately. Predictive transfer to the main scoreboard remains open.

## Backward inference from a known law

On `hasa-backward-forward`, [finite replay and clock construction](benchmarks/urhasa/backward_forward/README.md) extends the [SC and urHASA pilot](benchmarks/urhasa/sc_hasa/README.md) with exact history sets. The test separates identifying time, orienting a recording and choosing a cheap compatible explanation. An observation map shifted by one tick produced perfect replay and 248 incorrect time estimates. Independent calibration remains essential.

[Succession from unordered observations](benchmarks/urhasa/backward_forward/succession/README.md) extends the finite replay work on `hasa-backward-forward`. A short description can recover adjacency. An oriented boundary assumption can give a unique, reproducible and completely wrong direction. Compare against direct set coding and identical sets with reversed hidden truth.

[A shared state across histories](benchmarks/urhasa/backward_forward/common_present/README.md) tests how combining two unordered measurements can identify an event without identifying a direction. It also checks when a Semantic Composer plan gives exact cross-scale dynamics. In the finite comparison the composed and joint codes tied.

[Compositional Theory of Everything](benchmarks/urhasa/backward_forward/common_present/Compositional_Theory_of_Everything.md) asks whether agreement across scales can predict unseen measurements. A masked finite-table test separates prediction conditional on exact compatibility from prediction on unrestricted laws. Independent physical validation remains open.

[Compositional Theory of Everything on measured data](benchmarks/urhasa/backward_forward/common_present/physics/README.md) compares quantum systems in gravity across neutron, white dwarf and clock measurements. Direct algebra matches the tools at fixed scientific inputs. Test discovery separately by withholding the choice of primitives.

[Predictive constraints from connected measurements](benchmarks/urhasa/backward_forward/common_present/physics/loops/README.md) asks when a shared representation rules out an observation. Eleven mercury lines test transfer of a coordinate. The direct solution ties the compositional tools.

[Hidden mercury levels](benchmarks/urhasa/backward_forward/common_present/physics/loops/residuals/README.md) tests when disagreement can locate a missing distinction. The nominal check abstained on all 70 masks. Six supplied sites allowed accurate separation forecasts within a single source. Independent calibration is the next test.

[Choosing a gravity measurement](benchmarks/urhasa/backward_forward/common_present/physics/design/README.md) masks known neutron and clock observations before planning a six-transition test. An unmodelled starting-state offset can imitate the proposed short-range force. Establish the relative calibration before interpreting improved precision.

[Gravity tests across source positions and observing programmes](benchmarks/urhasa/backward_forward/common_present/physics/design/extension/README.md) connects the source-superposition and white dwarf work on `rsgl-replicated-graph-injection` to this branch. The proposed phase offset failed on four additional positions. Using Gaia inputs alone, the inverse stellar relation lost to the training median.
