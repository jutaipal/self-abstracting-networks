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

[Incomplete evidence](benchmarks/urhasa/noise/README.md) adds a worst-case test. Maximise coverage of a fixed expression catalogue under bounded observation corruption, translation error and acquisition cost. Verify every feasible branch against an independent oracle and expose failures when the assumed noise bound is wrong.

Test whether an outer writer can learn translations between supplied descriptions, compress its own rules and reuse those abstractions under fixed search limits. Preserve the original rules, check every emitted result and record abstentions. Compare against native search with the same attempt allowance. The [compiler pilot](benchmarks/urhasa/README.md) measures coverage, size and work separately. Predictive transfer to the main scoreboard remains open.

[Correspondence theory](benchmarks/urhasa/theory/README.md) extends the branch objective to retaining uniformly identified operations when some primitive translations remain ambiguous. Test correct coverage and wrong emissions independently of symbol recovery.

[Finite discovery](benchmarks/urhasa/discovery/README.md) now reports correct coverage, abstention and table work under hidden correspondences. The next test is to preserve those exact decisions with fewer explicit maps.

[Whole-connectome translation](benchmarks/connectome_mdl/README.md) on urHASA-connectome-mdl tests exact count recovery, executable costs and reversible graph prices. The next comparison is cross-receiver sharing beyond within-receiver grouping under matched rewiring and count controls.

[Connectome equation atlas](benchmarks/connectome_mdl/tour/README.md) links local H-ASA definitions to every output. Exact decoding and two fixed linear impulse rules now have separate tests. Independent physiological validation and a joint compiler for block boundaries remain open.

[Held-out physiology](benchmarks/connectome_mdl/responses/README.md) on urHASA-connectome-mdl tests unsegmented mathematical compositions on actual recordings. Worm pair prediction is close to the mean baseline. Larval olfactory timing transfers, while amplitude and the downstream fly circuit remain unresolved.

[Visual inputs to motor cells](benchmarks/connectome_mdl/pathways/README.md) on urHASA-connectome-mdl tests explicit error budgets and preserves rare source responses. The adult flow model supplies an R7 contrast for the right middle-leg tibia flexor motor neuron. Matched recordings from sight to muscle remain the next discriminating test.

[Flight control](benchmarks/connectome_mdl/pathways/flight/README.md) separates adult wing motor contrasts from mechanical controllability. The next validation requires matched wingbeat, torque and neural responses to new perturbations.

[Free-flight discovery](benchmarks/connectome_mdl/pathways/flight/discovery/README.md) on urHASA-connectome-mdl forecasts 135 measured manoeuvres from their first 20 ms. It fails the yaw and wiring-specificity tests. Matched sensory perturbations with wing, neural and pose recordings would probe whether the learned terms describe a controller or body dynamics.

[Matched fly feedback](benchmarks/connectome_mdl/pathways/flight/discovery/matched/README.md) on urHASA-connectome-mdl models body and wing histories in the same D. melanogaster recordings. Transfer to 73 new pitch movies favours coupling. Independent sensory manipulation with simultaneous motor, wing and body recordings remains the key to distinguishing neural control from passive mechanics.

[Independent visual replay](benchmarks/connectome_mdl/pathways/flight/discovery/matched/REPLAY.md) on urHASA-connectome-mdl isolates a modest visual contribution to attempted yaw. Six-coordinate transfer in a separate motor experiment fails for pitch and yaw. The same manoeuvre still needs sensory, motor, wing and pose measurements.

[Contact-level flight circuit](benchmarks/connectome_mdl/pathways/flight/discovery/matched/trace/README.md) on urHASA-connectome-mdl traces LPT27 and LPT49 through DNa10 and DNp26. The main open tests are selective perturbations of the two routes and simultaneous six-axis recording. Rightward yaw fails in the two-input neural and wing model.

[Anonymous flight circuit retrieval](benchmarks/connectome_mdl/pathways/flight/discovery/matched/trace/blind/README.md) on urHASA-connectome-mdl recovered eight of sixty hidden two-link paths from anonymous terminal groups. Global graph-only rankings recovered no primary families at 100. The next test is to predict branch-specific effects in a separate animal at a matched search budget. All six signed body axes remain open.

[Matched evidence for the proposed paths](benchmarks/connectome_mdl/pathways/flight/discovery/matched/trace/blind/flight/README.md) on urHASA-connectome-mdl distinguishes physical prediction from anatomical identification. The anonymous proposals include 390 paths with two positive counts. Terminal classification across dates failed. A lateralised input and simultaneous left/right motor readout would test the missing interaction. CONN-R07 to R09 remain pending.
