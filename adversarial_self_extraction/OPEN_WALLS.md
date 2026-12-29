# Open Walls & Unresolved Frontiers — Adversarial Self-Extraction

Following repository guidelines (`AGENTS.md`), every remaining failure, wall, or simplified proxy is recorded explicitly with four fields: **Goal**, **Where I stopped**, **Clues toward a solution**, and **Likely unlock**. Walls resolved in Phase 2 are explicitly marked below.

---

## Wall 1 (OPEN): Omniglot Image-Only Generative Fidelity Gap (`0.951` vs Renderer Ceiling `0.598`)

- **Goal:** Drive fresh 2D CNN/ResNet/Transformer discriminator AUROC on Omniglot generated characters down toward the renderer fidelity ceiling (`~0.60`), while keeping programs strictly interpretable and image-only during discovery.
- **Where I stopped:** Across Phases 1 and 2 (`D_ASE_v3_StrokeGraph`, 3 alphabet-grouped seeds), `D_v3` achieved **`maxAUC = 0.951`** (`neuralAUC = 0.951`, beating `A_BPL 0.956`, `C_AutoseedGraph 0.956`, `C_Autoseed2D 0.963`, `B_PixelMix 1.000`, `E_ConvVAE 1.000`), and **calibrated MAP top-down re-parsing (`beta_pix = 0.08`) substantially improved hidden human stroke recovery** (`MAE: 1.07 -> 0.963`, `within-1: 72.5% -> 76.3%`, `exact: 35.6% -> 38.1%`, `order: 0.604 vs 0.546 random`, `direction: 86.3%`). However:
  1. Image realism stayed far above the `0.598` parse-and-render ceiling.
  2. Once exact Monte Carlo `log Z` normalization was enforced on `GraphGuidedDrawingModel`, **0 lexicalized `autoseed_graph` 2-stroke/3-stroke motifs survived MDL** across 30 diverse alphabets (confirming that discrete stroke-shape graph tuples are too sparse to explain cross-script visual realism).
  3. Phase 1 Follow-Up 6B (removing post-render bitmap normalization) was falsified (`ceiling: 0.598 -> 1.000`).
- **Clues toward a solution:**
  1. Real Omniglot strokes contain **compound multi-inflection motor sub-strokes** (S-curves, hooked stems, serifed arches, loop-plus-tail strokes) plus **continuous joint multi-stroke spatial layout** (shared baseline, aspect ratio, bounding-box symmetry, relative stroke-length scaling) that independent per-stroke Gaussian geometry with single-parent discrete attachment cannot express.
  2. Even at `beta_pix = 0.08`, all three models (`A`, `C_AG`, `D_v3`) still selected nearly identical parses on the 4-grid candidate granularity set because the top-down program differences (~2–5 bits) remained smaller than pixel-fit changes between merge thresholds.
- **Likely unlock:** Replace independent per-stroke Bezier sampling with **continuous relational spatial-layout rules + multi-segment compositional motor splines** (e.g., bounding-box alignment, shared x-height/baseline, stroke-ratio couplings) paired with **wake–sleep amortized recognition** trained purely on self-generated `(program, render)` pairs (zero human strokes).

---

## Wall 2 (PARTIALLY CLOSED, REMAINING TABULAR/POLYPHONIC GAP): Music Realism vs 570k-Bit Causal Transformer

- **Goal:** Close the remaining held-out NLL and fresh critic AUROC gap between compact interpretable ASE (`~420–650 bits`) and the `570,496`-bit Causal Transformer on Mozart & Haydn public-domain string quartets, while preserving strong composer-specific identity.
- **Where I stopped:** Phase 2B (`D_ASE_v2_GraphHier`, 12 cycles, 3 quartet-grouped seeds) achieved major gains by adding **Level-2 Hierarchical Phrase-Motif Return rules (`motif_copy` at periods `p = 3, 4, 6, 8, 12`, discovered in 6/6 runs)** alongside 4-grams and merged classes:
  - **Held-out NLL closed to within `1.22–1.85 bits/phrase` of the 570k-bit Transformer** (`Mozart: 110.74b vs 108.89b`, `Haydn: 110.83b vs 109.61b`, achieving the **lowest Two-Part MDL of all models** at `29,139b / 40,479b`).
  - **Fresh neural AUROC dropped to `0.733` (Mozart) / `0.772` (Haydn)** (and down to `0.644 / 0.686` in 16-cycle Follow-Up 6C) at **~1,000× smaller model bits** than the Transformer (`0.517 / 0.544`), while 8-phrase Mozart-vs-Haydn composer persistence held at **`NN = 0.869 / LR = 0.922`** (Real `0.719 / 0.631`).
  - **Honest negative finding:** Concrete lexicalized `autoseed_graph` 3-node `graph_triad` rules (`0/6` retained) lost under MDL to parameterized Level-2 `motif_copy` rules, and fresh tabular GBDT/RF `maxAUC` remained around **`0.871–0.876`** (vs Transformer `0.734–0.746`).
- **Clues toward a solution:**
  1. The 16-symbol Vln1-plus-vertical-tension stream omits **explicit tonal key/scale-degree state (I–IV–V–I harmonic syntax)**, **independent cello bass counterpoint**, and **4-bar / 8-bar antecedent–consequent phrase-boundary markers**.
  2. Tabular critics (`GBDT/RF`) exploit global phrase-level token-histogram and transition-entropy drift that local causal rules only indirectly regulate.
- **Likely unlock:** Extend the representation to **explicit 2-voice (Vln1 + Cello) + harmonic-state tokenization** and add **Level-2 non-terminal phrase-chunk grammar induction** (Sequitur/CFG abstractions that transpose and invert motifs across bars).

---

## Wall 3 (RESOLVED IN PHASE 2): Rare-Exception Seed Variance on 2D Cellular Automata

- **Goal:** Achieve 100% seed-consistent recovery of both base CA rules and rare 2-row-back exceptions from scratch (`rules=0`).
- **Resolution (Phase 2A, Exp 2A-2):** Integrating `autoseed_graph.kmer_nd` 2D Huddinge-1 patch local maxima with `bimodal[:6]` in `core/engine.py` achieved **`F1 = 1.00`, `rare_recall = 1.00`, `maxAUC = 0.520`, `excessNLL = +0.0048b` across 3/3 seeds**.

---

## Wall 4 (PART A RESOLVED IN PHASE 2; PART B OPEN): Adversary Blindness & Non-Causal Global Potentials

- **Part A — Resolved (Phase 2A, Exp 2A-3):** Added strictly linear bag-of-tokens critic `D0_LinearBag` and tested `xor_lag5_6` parity across 3 seeds. `D_locked_D0_LinearBag` suffered genuine mathematical blindness (`val_AUC = 0.465–0.531`, `F1 = 0.00`, `fresh_maxAUC = 1.000`, `excessNLL = +14.82b`), while `D_ASE_Escalate` escalated automatically and achieved **`F1 = 1.00`, `fresh_maxAUC = 0.525`, `excessNLL = +0.002b` on 3/3 seeds**.
- **Part B (OPEN) — Certified Undirected / Non-Causal Partition Functions:**
  - **Goal:** Price arbitrary non-causal global EBM potentials cleanly under Two-Part MDL without forcing a causal ordering.
  - **Where I stopped:** In Phase 2C we implemented exact Monte Carlo `log Z` normalization (`256` base draws) for small stroke-graph tilts, which prevented invalid MDL estimates, but general high-weight undirected potentials require lower-variance estimators.
  - **Clues toward a solution:** Pair our exact causal base model $q_M(x)$ with **Annealed Importance Sampling (AIS)** and bidirectional sandwich bounds on $\log Z(\theta)$.
  - **Likely unlock:** General AIS/SNIS partition-function module in `core/` with bootstrap CIs integrated into the MDL gate.

---

## Wall 5 (NEW IN PHASE 2 — OPEN): Permutation-Equivariant Graph Discriminators on Dense Relational Graphs

- **Goal:** Recover all planted positive, rare 1-edit shoulder, and negative forbidden 3-node graph motifs simultaneously on moderate-to-dense labelled directed graphs (`p(+) ~ 31%`, `p(-) ~ 27%`).
- **Where I stopped:** Using `autoseed_graph.fastmotifs` inside ASE beat one-shot `C_AutoseedGraph_OneShot` (`0/3`) in both sparse graphs (**3/3** Coherent FFL recovery, `maxAUC: 0.631 -> 0.561`) and moderate-density graphs (**1/3** exact negative forbidden 3-cycle recovery with `w = -3.33`, `maxAUC: 0.689 -> 0.592`, which positive-only one-shot `autoseed_graph` cannot express). However, on moderate-density graphs, once Cycle 1 added the 1st-order `A-[+]->B` boost, our 2D adjacency-matrix CNN/PatchTransformer critics (`D1–D4`) dropped to **`val_AUC = 0.517–0.549`** even while tabular motif critics still detected **`maxAUC = 0.68–0.71`**.
- **Clues toward a solution:** Treating a graph adjacency matrix `(2, N, N)` as a 2D spatial image imposes the wrong inductive bias (spatial translation equivariance instead of **node permutation equivariance**), making 3-node relational isomorphism hard for small 2D CNNs at moderate edge density.
- **Likely unlock:** Add a **permutation-equivariant Message-Passing / 2-WL Graph Neural Network (`D_GNN`)** level to `core/discriminators.py` for graph-typed domains so discriminator residuals stay sharp across all motif densities, enabling simultaneous `3/3` recovery of dominant FFLs, rare 1-edit shoulders, and forbidden cycles.
