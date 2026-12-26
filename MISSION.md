# Research Intent and Objectives

> **Nothing is sacred except predictive performance.**
> Following the principle of delegation by intent—formulated in operational strategy by Helmuth von Moltke (1871)—this document specifies the **objective**, the **scoreboard**, and the **inviolable scientific constraints**. Every algorithm, representation, and prototype in this repository is expendable.

---

## 1. Ultimate Objective

Turn biology into a **quantitative, predictive hard science**—one in which biological outcomes and regulatory states can be predicted accurately from sequence, structure, and quantitative measurements rather than described retroactively through low-information verbal concepts.

Within this repository, that goal reduces to a concrete machine-learning and statistical-modelling target:
- **Beat strong end-to-end baselines** on out-of-sample sequence-to-expression prediction, 1-bp variant-effect prediction (VEP) calibration, rare/weak mechanism recovery, and sample efficiency.
- **Solve the prior-integration problem:** demonstrate architectures and training methods that genuinely combine high-information in vitro biophysical priors (such as TF–DNA binding energies and 3D steric geometry from [`jutaipal/TFin3D`](https://github.com/jutaipal/TFin3D)) with holistic cell-based measurements without rigidly handicapping the learner.

For the broader biological terrain and directives, see [`jutaipal/solving-biology`](https://github.com/jutaipal/solving-biology). For the theoretical foundation behind wide predictive modelling versus narrow concept-extraction, see [`jutaipal/reasoning_helper/THEORY_OF_EXPERIMENTAL_SCIENCE.md`](https://github.com/jutaipal/reasoning_helper/blob/main/THEORY_OF_EXPERIMENTAL_SCIENCE.md).

### Theory and practice together
**Principled solutions navigate incomplete information.** Pure theory without empirical testing drifts into over-abstraction; pure hacking without theory overfits the leaderboard and stalls on rare, masked, or out-of-distribution mechanisms. Combine mathematical and biophysical principles (identifiability, reachability, orthogonality, compressibility $k < X$) with rigorous empirical evaluation—keeping every principle that improves prediction and discarding any that does not.

---

## 2. Nothing Is Sacred (Explicit Authorisation to Future Models)

All current methods in this repository—including **self-abstraction, Hasse lattices, wake–sleep, wormholes, discrete graph rewrites, feature-first learning, and every existing prototype**—are **replaceable working hypotheses**, not requirements.

If you are a human researcher or a next-generation AI model:
- You are **explicitly authorised—and expected—to discard, replace, or bypass** any current architecture, loss function, or structural edit rule if an alternative wins cleanly on the locked scoreboard.
- **Ontology and capability-shift bypass:** You are also authorised to replace the intermediate representation or problem decomposition (for example, moving from 1D motif grammars to full 3D biophysical or multi-modal state models, or bypassing intermediate benchmarks if a new capability solves a higher-level estimand directly), *provided* you beat the locked scoreboard on the exact same provenance-clean held-out splits.
- Do not preserve an elegant idea that loses on out-of-sample predictive accuracy, VEP calibration, composability, or rare-mechanism recovery.
- Read [RESEARCH_SUMMARY.md](RESEARCH_SUMMARY.md) first as a **map of the terrain and known dead ends** (for example: naive Hasse traversal did not consistently beat random restarts; historical-median Jacobian sketches did not beat fixed factorisation), so you do not waste compute repeating failed paths.

---

## 3. Evaluation Criteria (The Scoreboard)

A method advances the project only when it improves on [LEADERBOARD.tsv](LEADERBOARD.tsv) across matched data, priors, and budgets:

1. **Out-of-sample & doubly-unseen predictive accuracy:** Lower error / higher correlation on held-out, homology-clean sequences *and* unseen cellular/combinatorial contexts (reporting the doubly-held-out quadrant separately from singly-held-out margins).
2. **1-bp Variant-Effect Prediction (VEP) & calibration:** Accurate local variant effects without flank clutter or aggregate-vs-local cancellation (GAME-compatible where applicable).
3. **Composability without re-measuring the composite:** Predict the behaviour of unseen multi-motif / multi-element combinations from separately characterised parts, with predictions committed before measurement.
4. **Rare and weak mechanism recovery:** High signed sensitivity and specificity on long-tailed, rare, or masked mechanisms—not just dominant motifs.
5. **Sample and cycle efficiency:** Reach prespecified prediction and recovery targets with fewer examples, fewer experimental cycles, and quantified wall-clock / memory cost.

---

## 4. Inviolable Scientific Constraints (Method Released)

Everything about *how* you solve the problem is released discretion. Only these scientific integrity constraints are fixed:

1. **Zero data leakage & pre-commitment:** Strict independence between discovery, validation/selection, and test splits, including homology filtering on biological sequences. Never select hyperparameters or models on test outcomes; commit predictions before measurement on prospective tests.
2. **No proxy, ceiling, or coverage gaming:** Report overall error alongside rare-mechanism recall, 1-bp VEP calibration, catastrophic error rate, coverage over the reference domain, and matched baseline comparisons (strong ridge/sparse, tuned CNNs, and oracle controls). Pair any assay reproducibility ceiling with a decision-utility / signal-to-noise floor (never claim success on a noisy ceiling). State explicitly what prior information each method sees.
3. **Full reproducibility and provenance:** Commit code, seeds, raw numerical outputs, negative results, and verbatim prompts per [AGENTS.md](AGENTS.md). Keep scientific scope strictly to computational modelling and understanding of biological data.

---

## 5. Theoretical Principles of "How" (and Released Discretion)

Only **mathematical and information-theoretic invariants** belong in *how* (subject to their stated assumptions; see [`jutaipal/reasoning_helper`](https://github.com/jutaipal/reasoning_helper)):

1. **Sufficiency & Data Processing Inequality:** $I(f(X); Y) \le I(X; Y)$ (Shannon, 1948; Cover & Thomas, 2006)—compression itself is not the flaw (a sufficient statistic can have $C \ll S$); verbal concepts fail when selected for communicability rather than predictive sufficiency for $Y$.
2. **Strict Concavity & Orthogonal Allocation:** Under any strictly concave information gain, allocating budget to unmeasured orthogonal residual directions strictly dominates over-verifying correlated, already-known directions (Jensen, 1906).
3. **Expected Conditioning vs. Misspecification & Support Exclusion:** Under the true joint distribution, conditioning reduces entropy *on average* ($H(Y \mid X, Z) \le H(Y \mid X)$, though not necessarily for every realisation $Z = z$; Shannon, 1948; Cover & Thomas, 2006), whereas misspecified priors add KL excess loss and excluding the true mechanism from the hypothesis support imposes an irreducible approximation floor (cf. Sutton, 2019).
4. **Compressibility & Cycle–Budget Law:** Simultaneous excitation exposes interactions invisible to one-factor-at-a-time probes when $k < X$ (Fisher, 1935; Candès & Tao, 2006; Donoho, 2006), and optimal batch width is governed by the cost geometry ($\alpha/\beta$) rather than fixed convention.

**All practice is released discretion:** specific neural architectures, training loops, optimisers, loss schedules, reversible graph edits, temporary expansion, and evidence-vs-execution gating are practical implementation choices—not invariants—and remain completely delegated to future executors.[^delegation-by-intent]

---

## References

- Candès, E. J., & Tao, T. (2006). Near-optimal signal recovery from random projections: Universal encoding strategies? *IEEE Transactions on Information Theory*, 52(12), 5406–5425.
- Clausewitz, C. von (1832). *Vom Kriege* (*On War*). Edited and translated by M. Howard & P. Paret (1976), Princeton University Press.
- Cover, T. M., & Thomas, J. A. (2006). *Elements of Information Theory* (2nd ed.). Wiley-Interscience.
- Donoho, D. L. (2006). Compressed sensing. *IEEE Transactions on Information Theory*, 52(4), 1289–1306.
- Fisher, R. A. (1935). *The Design of Experiments*. Oliver and Boyd.
- Goodhart, C. A. E. (1975). Problems of monetary management: The U.K. experience. *Papers in Monetary Economics*, Reserve Bank of Australia, Vol. 1; Strathern, M. (1997), *European Review*, 5(3), 305–321.
- Jensen, J. L. W. V. (1906). Sur les fonctions convexes et les inégalités entre les valeurs moyennes. *Acta Mathematica*, 30(1), 175–193.
- Moltke, H. von (1871). *Über Strategie* (*On Strategy*), in *Militärische Werke*, Vol. II, Part 2, pp. 287–293; English translation in Hughes, D. J. (Ed.) (1993), *Moltke on the Art of War: Selected Writings*, Presidio Press.
- Shannon, C. E. (1948). A mathematical theory of communication. *Bell System Technical Journal*, 27(3), 379–423; 27(4), 623–656.
- Simon, H. A. (1962). The architecture of complexity. *Proceedings of the American Philosophical Society*, 106(6), 467–482.
- Sutton, R. S. (2019). *The Bitter Lesson*. http://www.incompleteideas.net/IncIdeas/BitterLesson.html

[^delegation-by-intent]: Moltke (1871) formulated delegation by intent around the observation that detailed plans do not survive first contact with unexpected conditions (*"no plan of operations extends with any certainty beyond the first encounter with the enemy's main force"*; Hughes, 1993), complementing Clausewitz's (1832) concepts of *friction* and incomplete information (*fog*).


