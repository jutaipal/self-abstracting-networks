# Formal Theory of Inference-Time Self-Abstraction (ITSA)

**Branch:** `inference-time-self-abstraction` (`self-abstracting-networks`)  
**Formal Verification:** Pure **Lean 4.37.1**, zero external dependencies, zero `sorry`, zero warnings, standard axioms only (`[propext, Classical.choice, Quot.sound]`): [`proofs/InferenceSelfAbstraction.lean`](proofs/InferenceSelfAbstraction.lean) (**24 machine-checked theorems**).

> **Scope and non-novelty notice:** Every foundational component here—Counterexample-Guided Abstraction Refinement (CEGAR; Clarke et al., 2000), AGM belief revision (Alchourrón, Gärdenfors & Makinson, 1985), Lakatosian concept revision (*Proofs and Refutations*, 1976), prequential coding & online switching MDL (Dawid, 1984; Herbster & Warmuth, 1998; Grünwald, 2007), predictive coding / abductive structural updating (Friston; Peirce), Test-Time Training (Sun et al., 2020), and positive–negative Autoseed curvature / parallel-slope skirts (`AutoseedTheory`)—is **established prior art**. Nothing here is claimed as a standalone new mathematical theorem or universal learning algorithm. Our contribution is their **unified formalization as an extension of `self-abstracting-networks` + `autoseed` to inference time**, together with exact impossibility boundaries, resource-rational optimality thresholds, and zero-leakage empirical falsification.

---

## 1. Core Research Question

Conventional machine learning—and almost all prior branches of `self-abstracting-networks`—performs abstraction **offline during training** and freezes the representation at deployment. Humans routinely do something different: we infer inside a cheap, lossy abstraction $Z = \phi(X)$ until an **encountered inference step collides** with an internal constraint, a concrete check, an unexpected input anomaly, or sequential surprise—exposing that our abstraction collapsed a distinction that actually matters.

Note that this is **orthogonal to generating synthetic counterexamples** (adversarial probing, GAN/ASE discriminators, red-teaming), which is already heavily studied both in prior literature and in `adversarial-self-abstractor` / `adversarial-self-extraction`. Here we formalize **encounter-triggered, reversible, MDL-guarded self-abstraction *during inference***.

---

## 2. Information-Theoretic Boundary: *When* Can Inference Revise an Abstraction?

By Strand A (`formal-fog-theory:theory/STATISTICAL_IDENTIFIABILITY.md`) and [`blind_abstraction_impossibility`](proofs/InferenceSelfAbstraction.lean) / [`zero_signal_inference_impossibility`](proofs/InferenceSelfAbstraction.lean):
- No rearrangement of a lossy abstraction $Z = \phi(X)$ creates information absent from the test-time observables.
- On a single unlabeled test input whose concrete representation $X$ has been discarded and with no verifier/invariant, **no inference-time algorithm can know its abstraction is wrong**.

Inference-time abstraction revision is information-theoretically possible **if and only if at least one of four test-time signals exists**:
1. **Retained concrete detail + invariant/consistency check** ($A^*(X) > A^*(Z)$): multi-path contradiction across overlapping abstractions or a concrete invariant/verifier (Statistical CEGAR; `concrete_invariant_breaks_abstraction_blindness`).
2. **Input-side generative / signed Autoseed anomaly** ($P_G(X)$): the input $x$ lands in a forbidden crater, negative shoulder inside an enriched flank, or unseen feature co-occurrence (`negative_shoulder_invisible_to_global_floor`, `multiplicative_skirt_zero_false_collision`).
3. **Dormant training-time evidence memory** (lazy decompression): $x$ hits a previously logged unresolved counterexample boundary (`RECURSIVE_ICK.md`) stored outside the fast executable graph.
4. **Sequential / episode prequential feedback**: online surprise $-\log P_M(y_t \mid x_t)$ across a stream or test family $x_{1:m}$ (`collective_prequential_mdl_beats_static`).

---

## 3. Three-Timescale Architecture of Inference-Time Self-Abstraction (ITSA)

```
  Input x_t
     │
     ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ TIMESCALE 1 — FAST COMPRESSED PATH + SIGNED COLLISION TRIGGERS      │
  │ • Execute compact anchored graph G on Z = phi(x_t)  [cost c_fast]   │
  │ • Check cheap triggers:                                             │
  │   (a) Signed Autoseed-Anomaly / parallel-slope defect on x_t        │
  │   (b) Multi-hypothesis / concrete invariant contradiction           │
  │   (c) Dormant context-conditioned ick ledger hit                    │
  └───────────────┬─────────────────────────────────────┬───────────────┘
                  │ No collision (1 - p)                │ Collision (p)
                  ▼                                     ▼
          Return G(x_t) at O(c_fast)      ┌────────────────────────────────────┐
                                          │ EPHEMERAL ANCHOR-PRESERVING        │
                                          │ WORKSPACE  (Zero Global Mutation!) │
                                          │ • Local split β(g-c) + (β+δ)c      │
                                          │ • Concrete / higher-order check    │
                                          │ • Wormhole parallel bridge (0 bar) │
                                          │ • Log conditional ick into Ledger  │
                                          └─────────────────┬──────────────────┘
                                                            │
                                                            ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ TIMESCALE 2 — EPISODE / STREAM COLLECTIVE PREQUENTIAL MDL LEDGER    │
  │ • Single noisy collisions (n=1, |A| ≤ 2ε) stay EPHEMERAL            │
  │ • Promote episode-local structural revision ΔM ONLY when m aligned  │
  │   collisions satisfy:  m · gainPerObs > L(ΔM) + selBits             │
  │ • Soft escape hatch (≤ 1 bit overhead); caps promotions ≤ J0/(s+1)  │
  └───────────────────────────┬─────────────────────────────────────────┘
                              │ Across episodes (Sleep)
                              ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ TIMESCALE 3 — CROSS-EPISODE SOFT LIBRARY CONSOLIDATION              │
  │ • Amortize recurring episode revisions into soft library L          │
  └─────────────────────────────────────────────────────────────────────┘
```

---

## 4. Machine-Checked Theorem Map (`proofs/InferenceSelfAbstraction.lean`)

| Part | Lean 4 Theorem | Mathematical Law | Operational Consequence for ITSA |
|---|---|---|---|
| **1. Necessity & Blindness** | `blind_abstraction_impossibility` | $\phi(x_1)=\phi(x_2) \land f(x_1)\ne f(x_2) \implies \neg\exists g, g\circ\phi = f$ | Inference-time revision must retain access to concrete $X$ (or dormant features). |
| | `zero_signal_inference_impossibility` | $\text{obs}(w_1)=\text{obs}(w_2) \implies \text{revise}(\text{obs}(w_1))=\text{revise}(\text{obs}(w_2))$ | Unlabeled single-shot revision without invariants/anomalies is impossible. |
| | `concrete_invariant_breaks_abstraction_blindness` | Every coarse predictor on `a` fails `a XOR b`, while `concreteInvariant` detects the exact spurious output and separates the pair. | Formal CEGAR foundation for zero-label inference-time de-abstraction. |
| | `three_way_inference_gap_nonneg` | $(A_X-A_Z)+(A_Z-A_s)+(A_s-A_{\text{fit}})=A_X-A_{\text{fit}}$ (each $\ge 0$). | Separates abstraction blindness from capacity and search error. |
| **2. Compute–Risk** | `targeted_deabstraction_strictly_beats_both_extremes` | If $0<k<N$ and $0<c_{\text{exp}}<E_{\text{coll}}$, exact targeted ITSA strictly beats both static compressed and always-expanded inference. | Formal resource-rationality theorem for collision-gated inference. |
| | `false_alarm_budget_threshold` | $\text{costITSA} < \text{costStatic} \iff f\cdot c_{\text{exp}} < (k-d)(E_{\text{coll}}-c_{\text{exp}})$. | Exact false-alarm ceiling for collision detectors. |
| | `itsa_beats_always_expanded_iff` | At $d=0, c_{\text{exp}}>0$: $\text{costITSA} < \text{costAlwaysExp} \iff k+f < N$. | Bound on total expansion fraction. |
| **3. Anchors & Bridges** | `anchor_preserving_local_split_identity` | $\beta g + \delta c = \beta(g-c) + (\beta+\delta)c$. | Exact reversible local split of a collided abstraction. |
| | `local_split_zero_forgetting_on_anchors` | At $c=0$, revised output $= \beta g$ identically. | **Exact zero catastrophic forgetting** on uncollided inputs. |
| | `wormhole_inference_midpoint_no_barrier` | $(F+G-2y)^2 + (F-G)^2 = 2(F-y)^2 + 2(G-y)^2$. | Parallel workspace interpolation has zero squared-loss barrier. |
| | `soft_escape_hatch_inference_dominance` | Soft prior (`+1` bit) beats blank slate when valid and avoids rigid catastrophe when violated. | Justifies keeping all test-time priors soft and revisable. |
| **4. Noise Wall & MDL** | `single_noisy_collision_indistinguishable` | Under $\|\eta\|_\infty \le \varepsilon$, any $\|A\| \le 2\varepsilon$ has an exact pure-noise observation collision. | **Why $n=1$ noisy collisions MUST stay ephemeral.** |
| | `uncalibrated_n1_revision_accumulates_drift` | Uncalibrated $n=1$ updates accumulate $\ge T \cdot \text{drift}$ false bits over $T$ null queries. | Explains failure of greedy test-time editing under pure noise. |
| | `collective_prequential_mdl_beats_static` | Promotion beats static iff $L_{\Delta} + \text{selBits} < m \cdot g$. | Exact collective support threshold $m^*$ for Timescale-2 promotion. |
| | `adaptive_inference_guard_caps_promotions` | Strict descent by `selBits + 1` caps total promotions $k(\text{selBits}+1) \le J(0)$. | Guarantees finite stabilization on infinite inference streams. |
| | `ephemeral_workspace_zero_permanent_bloat` | Non-mutating workspace preserves $L(M_0)$ and future uncollided predictions. | Separates instance-level working memory from permanent knowledge. |
| | `collision_rejection_does_not_identify_repair` | `repairSplit` and `repairContext` both fix `(T,T,T)` yet disagree on `(T,T,F)`. | Mandates retaining competing repairs / $\sigma^2_{\text{struct}}(x)$ until resolved. |
| **5. Signed Autoseed** | `negative_shoulder_invisible_to_global_floor` | `(20, 12, 10)` has `12 > 5` (globally enriched) yet `2*12 < 20+10` (negative shoulder). | Why global rarity detectors miss interior negative-shoulder collisions. |
| | `multiplicative_skirt_zero_false_collision` | `multSquare = 0` on every product skirt $u_i v_j$, and $< 0$ under interaction defect $\Delta > 0$. | Prevents false-positive de-abstractions on normal motif flanks. |
| | `signed_collision_strictly_dominates_positive_only` | Signed trigger catches both `+6` burst and `-6` crater; positive-only misses `-6`. | Unifies positive Autoseed and `Autoseed-Anomaly` as inference triggers. |
| | `context_conditioning_flips_apparent_collision` | Omitted $b\cdot m$ can both cancel true $\delta\ne 0$ and fabricate $\delta=0$ collisions. | Inference ledger must store conditioning context (`RECURSIVE_ICK`). |
| **6. Collapses** | `collapse_to_static_when_exact_stationary` | At $k=0, f=0$, ITSA equals static compressed cost identically. | Zero overhead on stationary exact domains. |
| | `collapse_to_deterministic_cegar_when_noiseless` | At $\varepsilon=0, L_\Delta=0, \text{selBits}=0, g\ge 1$, threshold collapses to $m=1$. | Recovers classical CEGAR as exact noiseless limit! |
| | `collapse_to_fixed_library_when_prior_exact` | At $R_{\text{prior}}=0$, escape hatch is unused (`cost = L_prior + 1`). | Recovers static library transfer when prior holds. |

---

## 5. Verification Command

```bash
/home/agy/.local/lean-4.37.1-linux/bin/lean inference_self_abstraction/proofs/InferenceSelfAbstraction.lean
```
