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

[Online experiments](benchmarks/urhasa/online/README.md) start with no historical measurements. Compare adaptive and fixed spending limits, track simultaneous error coverage and retain persistent-fault failures.

[Calibration and repeat choice](benchmarks/urhasa/calibration/README.md) tests whether independent repeats predict an error bound for an entire adaptive experiment. Keep calibration risk separate from allowed translation error and count failed predictions before evaluating optimality.

[Incomplete evidence](benchmarks/urhasa/noise/README.md) adds a worst-case test. Maximise coverage of a fixed expression catalogue under bounded observation corruption, translation error and acquisition cost. Verify every feasible branch against an independent oracle and expose failures when the assumed noise bound is wrong.

Test whether an outer writer can learn translations between supplied descriptions, compress its own rules and reuse those abstractions under fixed search limits. Preserve the original rules, check every emitted result and record abstentions. Compare against native search with the same attempt allowance. The [compiler pilot](benchmarks/urhasa/README.md) measures coverage, size and work separately. Predictive transfer to the main scoreboard remains open.

[Correspondence theory](benchmarks/urhasa/theory/README.md) extends the branch objective to retaining uniformly identified operations when some primitive translations remain ambiguous. Test correct coverage and wrong emissions independently of symbol recovery.

[Finite discovery](benchmarks/urhasa/discovery/README.md) now reports correct coverage, abstention and table work under hidden correspondences. The next test is to preserve those exact decisions with fewer explicit maps.

[Measured interventions](benchmarks/urhasa/voice/README.md) test how much meaning survives a change of representation. Keep dictionary recovery separate from effects on held-out cases. A rejected composition must remain available for diagnosis.

[Vela vowel recovery](benchmarks/urhasa/voice/recovery/README.md) derives an acoustic vocabulary from two measurements of each anonymous recording. Check recovery, reversibility and perceptual vetoes separately. The current trial leaves connected singing and independent listeners open.

[Sung consonants and transitions](benchmarks/urhasa/voice/syllables/README.md) test inferred acoustic units against provided labels under the same H-ASA rollback. Keep whole-sequence statistics, crossing k-mers, label fidelity and listening separate. The next challenge is control over both consonants and vowels on an independently assessed changing pitch contour.

[MIT voicebank transfer](benchmarks/urhasa/voice/multisinger/README.md) separates a new voice from a new recording by a known voice. Retain local profiles until a pooled model beats them on both error and identity, including consonants.

[Audible voice transfer](benchmarks/urhasa/voice/multisinger/sharing/README.md) checks for absent attacks explicitly. A vowel can score perfectly after the consonant has vanished. Require joint transcriptions with negative and positive controls before reporting syllable success.

[Task sensitivity at multiple scales](docs/F45_TASK_CHECKS.md) tests which distinctions survive a representation and its decision. The [voice audit](benchmarks/urhasa/voice/multisinger/f45/README.md) separates anonymous discovery of local change from recognition of the requested sound.

[Connected voice and invalid composition](benchmarks/urhasa/voice/multisinger/identity/README.md) separates learning the connections, preserving the whole recording and naming its sounds. F29 requires joint observations or a justified interface. F45 tests whether the observer can detect a broken relation. The new benchmark leaves actual waveform trajectories intact. Generalising to unseen performers singing new words is open.

[Generating unseen words and melodies](benchmarks/urhasa/voice/multisinger/phrases/README.md) replaces the reconstruction reference with a predicted, continuous control trajectory. Require independent lyric and pitch checks, listener review and a held performer. The singer still sounds synthetic. Learn phrasing from complete recordings in which both notes and words change.
