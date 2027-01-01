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

## Active critic diagnostic

[Critic capacity and visibility](adversarial_self_abstractor/particular/critics/README.md) links the [model-size investigation](adversarial_self_abstractor/particular/landscape/README.md) to the [adversarial branch](https://github.com/jutaipal/self-abstracting-networks/tree/adversarial-self-abstractor/adversarial_self_abstractor). Require a way to challenge every hard feature grouping with a joint view. Use fresh evidence before accepting a repair. Reserve the word unidentifiable for alternatives with an actual indistinguishability argument.

## Voice diagnostic

[Reversible acoustic controls](signed_recursive_autoseed/reversible_voice/README.md) on `singer-reversible-primitives` tests whether a representation preserves distinct pronunciations. The parent `signed-recursive-autoseed` contains the v4 baseline. Acoustic separation is measurable here. Recognition by listeners remains untested.

[Vela](signed_recursive_autoseed/reversible_voice/VELA.md) on the same research branch tests acoustic feedback against a human reference and a frozen speech recognizer. Onset motion survived a partial rollback after a failed global timbre transfer.

[Human-first Vela](signed_recursive_autoseed/reversible_voice/human/README.md) on `singer-reversible-primitives` tests a waveform-level rollback with isolated sung vowels. The observer chooses the retained rank. Learning equivalent edits between representations remains open.
