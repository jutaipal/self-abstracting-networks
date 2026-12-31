# Finite-System Occam Solvability & Multi-Frame Foundations (2026 Capstone)

**Branch:** `unified-self-abstractor-api` · **Tests:** `149/149` passing (zero PyTorch/SciPy at import) · **Lean 4.16.0:** `0 sorry`, `0` custom axioms, `-DwarningAsError=true`.

## 1. The Core Question
> *In a finite physical/computational world at finite resolution $\varepsilon_r > 0$, respecting Occam's Razor and Two-Part MDL / finite Kolmogorov complexity, **what can and cannot be solved**, and **how many axiomatic representations are needed**?*

## 2. The Complete Three-Way Trichotomy (`FiniteOccamSolvabilityCapstone.lean`)

Every finite phenomenon at resolution $\varepsilon_r > 0$ falls into **exactly one** of three mutually exclusive regimes (`finite_system_occam_trichotomy`):

| Class | Condition | Representation & Solver | Examples |
| :--- | :--- | :--- | :--- |
| **Class I — Core Bimodal Occam-Solvable** | `MDL(♭ ⊕⊥ ♯) < L_raw` | **2 maximally complementary poles:**<br>• **Pole 1 (`♭` Crystal):** Stern–Brocot rationals (`0.111... = 1/9`), cyclic graphs, Heron–Newton implicit fixed points (`√2`, equilibria), holonomic generators (`π`, $\sin x$).<br>• **Pole 2 (`♯` Fluid):** Orthogonally deflated ($\langle f_C, f_F^\perp \rangle = 0$), far-OOD Mahalanobis-shrinking smooth residual.<br>• **Sleep consolidation:** collapses Fluid $\to 0$ whenever a shorter Crystal law is found. | Local exact physics/math laws, PWM/steric DNA binding, smooth protein DMS/NMR landscapes, cross-modal `DMS ↔ NMR` coupling. |
| **Class II — Sparse Witness-Triggered Frame 3+ (`Π`)** | `MDL(2 poles) ≥ L_raw` AND `MDL(3 poles) < L_raw` | **Sparse Kraft-coded 3rd+ pole** (`1/2 + 1/4 + 1/4 = 1`): triggered **only** when a confirmed residual witness + conflict-graph odd cycle (`FrameCover` / `FrameRewritingHypergraphTheory`) proves 2 frames cannot compress it within budget $B$. | Genome-scale ($L = 20\text{–}50$) global 3D CTCF/TAD loop topology & combinatorial cis-regulatory circuits ($2^L \gg \mathrm{tax}_3$), universe-scale global topology/entanglement ($L = 407$ past $2^{406} \approx 10^{122}$ holographic bits). |
| **Class III — Provably Incompressible / Noise** | `MDL ≥ L_raw` across all frames | **Holdout + FWER Rejection (`Tier 4`):** Strictly blocked from overfitting (`kolmogorov_incompressible_ceiling`: for any $K$-frame atlas of budget $B$, $> 50\%$ of arbitrary $N$-bit functions are incompressible once $B + 3 \le N$). | Pure sampling noise, cryptographic/random bitstrings, chaotic trajectories past Lyapunov shadowing horizon. |

## 3. Exact Mathematical Results Verified in Lean 4 (This Arc)

| Lean 4 Proof File | Core Verified Results |
| :--- | :--- |
| `FinitistGraphMathEquivalence.lean` + `Step2..4_Astra.lean` | Bounded-degree (`fan-in ≤ 2`) finite graph universality, congruence quotient, Two-Part MDL with `L(L)`, exponential DAG sharing, `S3_M1` finite ambiguity shrinking, `S3_M2` finite-horizon certified shadowing, $\varepsilon_r / \varepsilon_s$ separation, cycle vs. truncation. |
| `UniversalProjectorCoarseToFine.lean` | Coarse-to-fine $\varepsilon_r$ schedule, MDL selection, Hop-2 fixed-point idempotence. |
| `DiscoveryVerificationPeelerTheory.lean` | Astra's indistinguishable-hypothesis lower bound `(k-1)(1-δ)`, retention-budget recall ceiling `≤ B/k`, final-layer FWER `≤ α` without perfect early rejection, reversible peeling & dormant recovery. |
| `NeuralMathOptimalBalanceTheory.lean` | Exact integer orthogonal Fluid deflation `⟨f_C, f_F⊥⟩ = 0`, SAN+Neural Kantorovich dominance & zero-residual collapse, far-OOD shrinkage back to physical Math, $O(1/(K(K-1)))$ multi-paradigm diminishing returns + sparse blind-spot unlock. |
| `RepresentationalInfinityCollapseTheory.lean` | Separates `0.111...` (base-artifact rational collapse at $\varepsilon_r = 0$), `√2` (no base works, 1-node Heron cycle collapses quadratically), `π` (finite generator vs. exponential $M^D$ static table), and Cantor–Turing uncomputables ($\varepsilon_r$-invisible on any finite prefix). |
| `BimodalGaugeTypeTheory.lean` | Lawvere-enriched additive $\varepsilon$-paths (`ε₁ + ε₂`, strict transitivity fails), Crystal $\leftrightarrow$ Fluid non-uniqueness as a gauge symmetry fixed by orthogonal slicing, Wake–Sleep fiber contraction, finite-domain diagonalization (`K` frames always miss a task), and non-vacuous infinite vanishing-tail cutoff. |
| `ScaleDrivenThreeAxiomsTheory.lean` | Toy scale (`L = 4`: 2 axioms win) vs. genome scale (`L = 20, 50`: 3rd axiom wins by $800\times$ to $10^{11}\times$) vs. universe holographic bound (`2^406 ≈ 10^122` bits) + 3-pole Cohesive Triad (`♭, ♯, Π`) irreducibility. |
| `FrameRewritingHypergraphTheory.lean` | Completes Astra's general hypergraph forbidden-subset criterion (`two_frames_iff_no_monochromatic_forbidden`, zero `Classical.choice`) + budget-bounded proof rewriting breaking/enforcing odd-cycle triangles. |
| `NoUniqueAxiomSystemTheory.lean` | Constructive refutation of literal uniqueness (incompatible twin frames + vanishing polynomial `f(x) + ∏_{k<N}(x-k)`), constructive "one of the 2" theorem (`independent_two_frame_necessity_forces_exclusive_problems`), joint-capacity counterexample (`0` exclusive problems yet 2 frames needed), and `N` of `N+1` known still leaving last unknown solvable by BOTH or NEITHER. |
| `ProbabilisticAxiomPairInequality.lean` | Exact finite pair-conflict lower bound `P ≥ 2(N-K₁)(N-K₂)/N²`, `M`-sample union bound `P ≥ 1 - (K₁/N)^M - (K₂/N)^M → 1` exponentially, and remaining-unknowns / last-one worst-case inequality `p ≥ 1 - (O + U) / R`. |
| `FiniteOccamSolvabilityCapstone.lean` | Sparse Kraft 3-frame coding (`1/2 + 1/4 + 1/4 = 1`), exact 3-frame MDL dominance, Kolmogorov incompressibility ceiling, complete 3-way Occam trichotomy, and shared-axiom cross-domain transfer (`Music ↔ Math`). |

## 4. Runnable Pure-NumPy Engine Components (`san/hasa/` & `san/visionary/`)
- `san/hasa/math_graph_projector.py` — Bidirectional coarse-to-fine `Math ↔ Graph` projector with Tier-1 Stern–Brocot rationals, Tier-2 Heron–Newton implicit fixed points, Tier-3b orthogonally deflated far-OOD-shrinking smooth residual, Sleep collapse, and Tier-4 pure-noise rejection.
- `san/hasa/frame_consolidator.py` — Astra-aligned `SelfAbstractingFrameConsolidator`: conflict-graph BFS bipartite 2-coloring, explicit `build` frame synthesis, odd-cycle witnesses, and self-abstracting proof rewriting (`alternatives_iff`) collapsing `3 → 2 → 1` frames within budget.
- `san/hasa/topology.py` — Astra-audited `ReversibleTopologicalPeeler` with midrank `_rank_gauss` tie fix, cumulative orthonormal basis peeling, dormant univariate/XOR recovery, and exploratory topology-directed feature generation.
- `san/hasa/cross_modal.py` — OOD cross-modal `DMS ↔ NMR` detection, multi-channel routing, and `merge_cross_modal_models` with orthogonal-deflated capacity-collapsing Red Plenty stabilizer.
- `san/visionary/creativity_vectors.py` — Exact 4-way Pythagorean decomposition (`Ordinary ⊕ Associative ⊕ Visionary ⊕ Noise`).

## 5. Honest Open Walls (2027 Acid Test)
1. **Real experimental biology & medicine benchmarks:** Head-to-head OOD evaluation of `Crystal ⊕⊥ Fluid + FrameConsolidator` on real `BMRB NMR ↔ MegaScale DMS`, `Domainome 1.0`, `K562 lentiMPRA / CAGI5`, and clinical cohorts.
2. **True primitive invention (`M1`):** Discovering genuinely new implicit/differential/topological operators outside a pre-declared operator bank.
3. **Full foundational meta-theory:** Intrinsic synthetic smoothness, higher 2-paths for active experimental disambiguation (`S3_M1`), and normalization for cost-graded types.
