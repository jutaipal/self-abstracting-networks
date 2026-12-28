# `autoseed_algo` Plan: Graph-Compressing, Equivalence-Quotiented, Rarity-Prioritized Algorithmic Priors for `adversarial-self-abstractor`

> **Core Thesis:** Every algorithm/model is a computation graph. We already possess the atomic primitives, and **incompressible algorithms do not compress graphs by definition** — so `autoseed_algo` should retain **only canonical equivalence classes that strictly compress the corpus of falsification-surviving computation graphs ($\Delta L_{\text{graph}}([A]) > 0$)** while exceeding matched structural and overfit nulls. Within that strictly compressing library, we track **both equivalence and frequency of use**, and apply the `reasoning_helper` exploration rule: **common compressors peel bulk variance first, while rare, deep compressors receive top priority once common algorithms saturate.**

---

## 1. Why All Four Constraints Are Necessary Together

| Principle | What Goes Wrong Without It | Role in `autoseed_algo` |
|---|---|---|
| **1. Strict Graph Compression ($\Delta L_{\text{graph}}([A]) > 0$)** | Library bloats with one-off incompressible hacks and memorized patches; violates MDL. | Hard admissibility gate: an algorithm enters $\mathcal{L}$ **only** if factoring out its equivalent occurrences strictly reduces total graph description length $L(\mathcal{L}) + L(\mathcal{G} \mid \mathcal{L})$. |
| **2. Canonical Equivalence ($A \mapsto [A]$)** | One common algorithm written 20 syntactic ways splits its counts — failing to compress and masquerading as 20 "rare" algorithms (aliasing). | Structural + algebraic + behavioral (`J/H` derivative-geometry) quotienting collapses equivalent DAGs into one canonical class $[A]$ **before** counting frequency or compression. |
| **3. Frequency of Use ($n([A]),\, f([A])$)** | Cannot distinguish exhausted mainstream workhorses from under-explored rare mechanisms. | Measured strictly on equivalence classes $[A]$ across falsification-surviving graphs $\mathcal{G}_{\text{surv}}$. |
| **4. Rarity Priority (`reasoning_helper`)** | Standard DreamCoder/Stitch weighting ($-\log f([A])$) keeps re-proposing common idioms that have already discovered everything they can. | Decouples **search order** from **acceptance**: after common compressors peel bulk variance, **rare deep compressors** (low $n([A]) \ge 2$, high per-occurrence compression $s([A])$ and high post-peeling lift) are proposed first, still gated by strict validation MDL. |

---

## 2. The Exact Graph-Compression Arithmetic for Rare vs. Common Algorithms

For a canonical equivalence class $[A]$ with internal description length $s([A])$ bits, interface/wiring overhead $c_{\text{wire}}([A])$ bits per call site, and equivalence-quotiented occurrence count $n([A])$ across the surviving graph corpus $\mathcal{G}_{\text{surv}}$:

$$\Delta L_{\text{graph}}([A]) \;=\; \underbrace{(n([A]) - 1)\, s([A])}_{\text{repeated subgraph bits saved}} \;-\; \underbrace{n([A])\,\big(\log_2 |\mathcal{L}| + c_{\text{wire}}([A])\big)}_{\text{symbol pointer + wiring cost}}$$

This single equation cleanly separates **three regimes**:
1. **Incompressible Algorithms ($\Delta L_{\text{graph}} \le 0$):** One-off structures ($n([A]) = 1$) or noisy/random graphs (like Track A's rewired nulls & trained RNNs at `1.00×` compression). **Eliminated automatically by definition.**
2. **Abundant Shallow Compressors (high $n([A])$, small $s([A])$):** E.g., `linear + sigmoid`, `shift_conv + lse`. Positive $\Delta L_{\text{graph}}$ driven by sheer frequency. Useful only for **Phase A fast bulk peeling**.
3. **Rare Deep Compressors (low $n([A]) \ge 2$, large $s([A])$):** E.g., multi-node defensive/structural circuits (`norm_floor_gate`, `epistemic_disagreement_abstain`, `foreground_mask -> pool`, `paired_coordinated_rewrite`, sparse 2D contact potentials, hierarchical RG modules). They achieve $\Delta L_{\text{graph}}([A]) > 0$ **despite low frequency** because each occurrence compresses a substantial multi-node sub-DAG — making them the exact high-leverage targets for **Phase B (`reasoning_helper`)**.

---

## 3. Five-Stage Execution Plan

### Stage 1 — Canonical Algorithmic Equivalence Quotienting (`A -> [A]`)
Map any candidate white-box / `ComposedAbstractionModel` computation DAG into a canonical class $[A]$ in two layers:
1. **Structural & Algebraic Normalization:** Typed directed DAG over atomic `FQW`/white-box operators; canonicalize commutativity, associativity, dead nodes, rescaling symmetries, and Weisfeiler–Lehman / canonical graph labels (reusing Track A's exact graph canonicalizer).
2. **Behavioral & Derivative-Geometry Quotienting:** Extend `adversarial_self_abstractor/abstraction_discovery.py` (`quotient_operator_catalog` + `profile_blackbox_geometry`) to verify functional equivalence on a standardized domain-agnostic probe suite: two DAGs with matching standardized output behavior and matching `J/H` invariants (`locality`, `shift_equivariance`, `flip_invariance`, `interaction_ratio`, `hessian_rank1`, `hessian_sparsity`) merge into the same canonical equivalence class $[A]$.
- **Tracked metadata per class:** canonical representative, syntactic alias count (how many surface forms collapsed into $[A]$), and internal code length $s([A])$.

### Stage 2 — Surviving Graph Corpus & Dual Matched Nulls
Collect computation DAGs across diverse `ASA` runs, synthetic mechanism benchmarks (B1/B2/shift/reachability traps), and biological/vision/hardware domains:
- **Observed Corpus ($\mathcal{G}_{\text{surv}}$):** Computation DAGs that pass full `ASA` falsification (validation NLL/MDL + zero-homology OOD + neutral-flank VEP clutter + catastrophic-error audits).
- **Null 1 — Structural Null ($\mathcal{N}_{\text{struct}}$):** Arity- and type-preserving configuration-model rewirings of $\mathcal{G}_{\text{surv}}$ (identical to Track A's CPU/connectome null).
- **Null 2 — Overfit / Failed-Falsification Null ($\mathcal{N}_{\text{fail}}$):** Computation DAGs that fit training data well **but fail** OOD, VEP clutter, or catastrophic-error gates. Requiring excess compression over $\mathcal{N}_{\text{fail}}$ filters out memorization idioms.

### Stage 3 — Hierarchical RG Graph-Compression Discovery (`autoseed_algo`)
Run **Track A's Hierarchical RG Graph Autoseed** (enhanced with **non-subtractive shoulder search** so abundant shallow compressors cannot mask rare deep compressors) on the equivalence-quotiented DAG corpus $\mathcal{G}_{\text{surv}}$:
- **Admissibility Gate (both required):**
  1. Strict graph compression: $\Delta L_{\text{graph}}([A]) > 0$ (zero incompressible algos kept).
  2. Empirical null excess: $p_{\text{emp}}([A]) \le \alpha$ against both $\mathcal{N}_{\text{struct}}$ and $\mathcal{N}_{\text{fail}}$.
- **Recursive RG Coarsening:** Contract accepted Level-1 compressing classes into macro-nodes and repeat to discover Level-2 / Level-3 hierarchical algorithmic motifs (analogous to `Half-Adder -> Full-Adder -> 2-bit slice` in Track A).
- **Record per certified class $[A] \in \mathcal{L}$:**
  - Frequency of use $f([A]) = n([A]) / |\mathcal{G}_{\text{surv}}|$,
  - Per-occurrence compression $s_{\text{net}}([A]) = \Delta L_{\text{graph}}([A]) / n([A])$,
  - Total compression $\Delta L_{\text{graph}}([A])$,
  - Historical **post-peeling lift** $\hat{U}([A] \mid \mathcal{C}_{\text{common}})$ on residual NLL, tail-95% NLL, catastrophic error, and B2 clutter after common classes have already fired,
  - Continuous `J/H` derivative-geometry signature $\text{geom}([A])$ (for smooth matching to any black-box residual!).

### Stage 4 — Two-Phase `reasoning_helper` Integration in `proposer_router.py` (`EKI` + `FQW`)
Keep `ASA`'s reversible MDL acceptance gate completely intact, and upgrade only the **prior library & proposal order**:
- **Phase A (Fast Bulk Peeling):** Run `Tier 0 (simple)` + high-frequency compressing classes ($f([A]) \ge f_{\text{hi}}$) first to clear bulk variance cheaply and expose the true residual $r = Y - f_{\text{common}}(X)$ and AI-advantage weight $w_{\text{adv}}(x_i)$.
- **Phase B (Rare-Compressor Exploration):** Once Phase A plateaus (validation NLL still above noise floor, or catastrophic-error / OOD / B2 clutter remains), rank remaining certified graph-compressing classes $[A] \in \mathcal{L}$ by:

$$\text{Priority}([A] \mid r) \;\propto\; \underbrace{\mathbb{I}[\Delta L_{\text{graph}}([A]) > 0 \;\wedge\; p_{\text{emp}} \le \alpha]}_{\text{strictly compressing \& non-null}} \cdot \underbrace{\frac{s_{\text{net}}([A])}{(f([A]) + \tau)^\gamma}}_{\text{deep \& rare compressor bonus}} \cdot \underbrace{\text{Sim}\!\big(\text{geom}([A]),\, \text{profile}_{J,H}(r)\big)}_{\text{residual } J/H \text{ match}} \cdot \underbrace{\hat{U}([A] \mid \mathcal{C}_{\text{common}})}_{\text{post-peeling yield}}$$

- **Soft Reversible MDL Acceptance Gate:** Every proposed class is injected as a soft `EKIPrior` and accepted **only** if it lowers full two-part MDL $L(\mathcal{L}) + L(M \mid \mathcal{L}) + L_{\text{obs+int}}(D \mid M)$ on validation without regressing OOD/clutter/catastrophic error. Bad priors are rejected cleanly (zero forced transfer).

### Stage 5 — Zero-Homology Meta-Benchmark (Falsifying `autoseed_algo`)
Evaluate under a **strict Zero-Homology Task Split** (preventing meta-homology leakage):
- **Meta-Train Task Families (mine $\mathcal{L}$):** Synthetic sequence/motif syntax, reachability-trap factorizations, and 1D shift/clutter tasks (with planted rare deep algorithmic mechanisms alongside abundant shallow ones).
- **Held-Out Unseen Meta-Test Task Families (evaluate $\mathcal{L}$):** Unseen domains/mechanism combinations (e.g., 2D vision shifts/clutter/Fog-0.88 norm collapse, unseen protein/VEP interaction structures).
- **Five Head-to-Head Controls (equal proposal/compute budget):**
  1. `FQW-flat` (no learned prior — baseline),
  2. `Unfiltered-Library` (keeps incompressible $n=1$ algos — tests whether the strict compression gate prevents bloat & slows search),
  3. `Freq-Prior` (standard DreamCoder/Stitch frequency-weighted prior — favors common algos),
  4. `No-Equivalence Rarity` (rarity-weighted *without* Stage 1 equivalence quotienting — tests aliasing failure),
  5. **`autoseed_algo`** (Equivalence + Strict Graph Compression $\Delta L_{\text{graph}} > 0$ + Dual Null + Rarity-Prioritized Phase B).
- **Primary Scoreboard Metrics:**
  - Rounds / compute to recover **rare & reachability-trapped mechanisms** (B1),
  - Locked-test NLL, **Tail-95% NLL**, and **Catastrophic Error Rate (`|y - p| > 0.85`)**,
  - B2 neutral-flank clutter reduction,
  - Total corpus + library bit-length $L(\mathcal{L}) + \sum_t L(M_t \mid \mathcal{L})$ (B3 compression),
  - **Negative-transfer rate** on tasks whose ground truth is outside $\mathcal{L}$ (must remain near `0%` via the soft MDL gate).
