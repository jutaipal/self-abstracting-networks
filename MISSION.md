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

[Hierarchical graph conversion](benchmarks/polynomial_graph/hierarchy/README.md) extends this branch to paid nested definitions, local cone inspection and reversible repricing. The benchmark isolates storage, with no task-transfer claim.

[Reversible neural compilation](benchmarks/neural_graph/README.md) tests bit-exact archives and executable nested signed sums on trained ReLU networks. The strongest tested execution plan uses equal prices. The benchmark distinguishes reusable arithmetic from compression due to weight distributions.

[Float32 primitive discovery](benchmarks/float_primitives/README.md) extends the neural graph writer to approximate pair sharing. It separates a coefficient-error limit, held-out predictive checks, optional class deferral and actual runtime. The price-cycle comparison covers independently optimized interval proposals.

[Persistent neural primitives](benchmarks/primitive_transfer/README.md) examines whether four cumulative rounds on float32 weights can carry operations and entire expressions between networks trained on disjoint examples. Distinguish gains from hierarchical coding from any advantage over shuffled donors and fixed geometric dictionaries.

[Functional neuron alignment](benchmarks/aligned_transfer/README.md) tests whether matching unlabelled activation traces allows donor programs to transfer between independent fits. Match correlations reached 0.51. After paying for recoverable order, the four-round writer tied most shuffled controls. The next discriminating test is a paid block reference with a coded residual.

[Approximate transfer and hierarchical residuals](benchmarks/residual_transfer/README.md) separates conditional prediction of another network's weights from total deployment cost. Real templates beat matched shuffles. Local residual coding produced the identical model for fewer bytes. The output layer has the strongest saving per coefficient.

[Recipient-derived prediction](benchmarks/recipient_transfer/README.md) uses an already decoded middle matrix to predict both adjacent layers. At fine precision a 24-model collection saved 270 bytes including the compact decoder extension and preserved every tested decision. The larger reference decoder failed to repay its cost. Test on new architectures against stronger local codes.

[Single-source weighted translation](benchmarks/weighted_translation/README.md) tests H-ASA on the original float32 networks. One input and a changed MDL price moved 0%, 59.45%, 93.48% and 100% of coefficients into signed-sum circuits. The reverse pass recovered every parameter. Graph-only programs used 2.05 times the literal bytes and showed no reliable order advantage. Test paid vocabulary growth across cycles after resetting the prices.

[Keeping a codebook after translation](benchmarks/weighted_translation/return_code/README.md) saved 27,397 bytes including the decoder versus SNR1 on the 24 models. Reading the same prefixes directly from float32 gave identical output. A pooled recipient book saved 166 more bytes. Test cross-port patterns against direct extraction and independent architectures before attributing a benefit to graph conversion.

[Nonlinear response transfer](benchmarks/nonlinear_transfer/README.md) tests retention across graph and equation prices. Restoring inversion gave 16/16 binary response tables in a bounded search, also achieved by a deeper fresh pass. The retained rule lost 1,771 bytes against direct PFX1 on 24 float32 networks. Matching the size of first-layer edits reduced a 518 versus 8 decision gap to 5 versus 8. Test continuous responses on another architecture against direct evaluation and equally sized interventions.

[Continuous interactions](benchmarks/continuous_transfer/README.md) follows a threshold correction through three hidden layers. Retention shortened the specified search and preserved every tested choice. Its exact archive lost 1,932 bytes to pooled direct coding. Spatial contrasts repeated on other images, with much of the centre effect captured by a constant score correction. Test image-specific residual prediction without the full graph against a calibrated linear control.

[Prediction from the two part responses](benchmarks/part_residuals/README.md) transferred two learned terms to sixteen networks with lower centre-split score error than linear regression. Exact conditional storage cost 90,602 bytes against 95,824 direct and 89,790 linear in the first panel. Sending both parts raised the bill to 279,800 bytes. One term narrowly beat linear on longer correlated streams. Next, test frozen one-term and generic product rules on genuinely new images with independently available part measurements, charging every side channel.

[Selective graph reconstruction](benchmarks/boundary_replay/README.md) caught all 234 ordinary part-response disagreements, with 18 misses under translation and a larger archive than direct coding. Progressive precision and a calibrated difference check preserved every tested trained-network choice at 684,197 versus 967,342 bytes. Direct deployment at the fallback precision cost 681,078 bytes. Test whether decoding selected subgraphs beats that baseline at fixed calibration and speed on a new image source.
