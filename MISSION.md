# Commander's Intent (*Auftragstaktik*)

> **Nothing is sacred except predictive performance.**
> Follow Helmuth von Moltke's principle of mission command (*Auftragstaktik*): this document specifies the **objective**, the **scoreboard**, and the **inviolable scientific constraints**. Every algorithm, representation, and prototype in this repository is expendable.

---

## 1. Ultimate Objective

Turn biology into a **quantitative, predictive hard science**—one in which biological outcomes and regulatory states can be predicted accurately from sequence, structure, and quantitative measurements rather than described retroactively through low-information verbal concepts.

Within this repository, that mission reduces to a concrete machine-learning and statistical-modelling target:
- **Beat strong end-to-end baselines** on out-of-sample sequence-to-expression prediction, 1-bp variant-effect prediction (VEP) calibration, rare/weak mechanism recovery, and sample efficiency.
- **Solve the prior-integration problem (calibration first, architecture second):** demonstrate architectures and training methods that combine high-information in vitro biophysical priors (such as TF–DNA binding energies and 3D steric geometry from [`jutaipal/TFin3D`](https://github.com/jutaipal/TFin3D)) with holistic cell-based measurements without rigidly handicapping the learner. Because independent assays sit on distinct unknown monotone/nonlinear scales and library biases, separate **assay-specific calibration/nuisance layers** (anchored on shared reference controls where available) from the **shared biophysical core** before enforcing prior agreement.
- **Preserve value-free distributional sufficiency during abstraction:** do not collapse internal representations onto a single scalar loss (such as global MSE) that discards rare or asymmetric-cost mechanisms; keep supported residuals intact down to the empirical assay reproducibility ceiling (`P2`) and branch (`H_split`) when cross-context or cross-assay residuals exceed `P2`.

For the theoretical foundations across the ecosystem, see:
- [`jutaipal/reasoning_helper/THEORY_OF_EXPERIMENTAL_SCIENCE.md`](https://github.com/jutaipal/reasoning_helper/blob/main/THEORY_OF_EXPERIMENTAL_SCIENCE.md) — wide active learning vs. concept-based wedges (`F01–F42`).
- [`jutaipal/solving-biology`](https://github.com/jutaipal/solving-biology) — L1–L7 terrain, reproducibility ceilings (`P2`), composability (`Criterion C`), and command-by-intent doctrine.
- [`jutaipal/composable-science`](https://github.com/jutaipal/composable-science) — formal communication laws (Blackwell sufficiency, fact–value separation, physical calibration anchors, provenance-checked composition, and `H_split` context branching).

### Theory and practice together
**Principled solutions push through the fog of war—only when empirically coupled.** Pure theory without empirical testing drifts past the culminating point into over-abstraction; pure hacking without theory overfits the leaderboard and stalls on rare, masked, or out-of-distribution mechanisms. Combine mathematical and biophysical principles (identifiability, reachability, orthogonality, compressibility $k < X$, `P2`-gated residuals, and anchored cross-assay calibration) with ruthless empirical evaluation—keeping every principle that measurably improves held-out prediction and discarding any that does not.

---

## 2. Nothing Is Sacred (Explicit Authorisation to Future Models)

All current methods in this repository—including **self-abstraction, Hasse lattices, wake–sleep, wormholes, discrete graph rewrites, feature-first learning, and every existing prototype**—are **replaceable working hypotheses**, not requirements.

If you are a human researcher or a next-generation AI model:
- You are **explicitly authorised—and expected—to discard, replace, or bypass** any current architecture, loss function, or structural edit rule if an alternative wins cleanly on the locked scoreboard.
- Do not preserve an elegant idea that loses on out-of-sample predictive accuracy, VEP calibration, or rare-mechanism recovery.
- Read [RESEARCH_SUMMARY.md](RESEARCH_SUMMARY.md) first as a **map of the terrain and known dead ends** (for example: naive Hasse traversal did not consistently beat random restarts; historical-median Jacobian sketches did not beat fixed factorisation), so you do not waste compute repeating failed paths.

---

## 3. Victory Criteria (The Scoreboard)

A method advances the mission only when it improves on [LEADERBOARD.tsv](LEADERBOARD.tsv) across matched data, priors, and budgets:

1. **Out-of-sample predictive accuracy:** Lower error / higher correlation on held-out, homology-clean sequences and unseen combinatorial contexts, reported relative to the empirical assay reproducibility ceiling (`P2`) where available.
2. **1-bp Variant-Effect Prediction (VEP) & calibration:** Accurate local variant effects without flank clutter or aggregate-vs-local cancellation (GAME-compatible where applicable).
3. **Rare and weak mechanism recovery:** High signed sensitivity and specificity on long-tailed, rare, or masked mechanisms—not just dominant motifs—preserving cross-context `H_split` distinctions rather than averaging conflicting contexts.
4. **Sample and cycle efficiency:** Reach prespecified prediction and recovery targets with fewer examples, fewer experimental cycles, and quantified wall-clock / memory cost.

---

## 4. Inviolable Constraints (Rules of War, Not Tactics)

Everything about *how* you solve the problem is free. Only these scientific integrity constraints are fixed:

1. **Zero data leakage & explicit provenance dependence:** Strict independence between discovery, validation/selection, and test splits, including homology filtering and tracking shared input libraries, reagent lots, or experimental barcodes (`F08`, `F17`). Never select hyperparameters or models on test outcomes.
2. **No proxy gaming & power-gated negatives:** Report overall error alongside rare-mechanism recall, 1-bp VEP calibration, catastrophic error rate, empirical `P2` ceilings, and matched baseline comparisons (strong ridge/sparse, tuned CNNs, and oracle controls). Separate low-power dropout from powered neutral calls (`F23`) and state explicitly what prior information and calibration anchors each method sees.
3. **Full reproducibility and provenance:** Commit code, seeds, raw numerical outputs, negative results, and verbatim prompts per [AGENTS.md](AGENTS.md). Keep scientific scope strictly to computational modelling and understanding of biological data.
