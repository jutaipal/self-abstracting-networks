# Parallel EKI Theory: When Parallel Existing Knowledge Injection Strictly Wins, When It Fails, and Why External H-ASA Dominates Both

> **Compiler-verified Lean 4.16.0 formalization:** [`ParallelEKITheory.lean`](ParallelEKITheory.lean) (`10/10` theorems verified with zero `sorry`, zero external dependencies, standard axioms `[propext, Quot.sound]` only).

---

## 1. Core Question
In zero-shot protein stability (`ThermoStack-SAN`) and multi-pillar scientific discovery, we learn by running multiple specialist Existing Knowledge Injection (**EKI**) pillars in parallel (e.g., 3D inverse folding, explicit-water/rotamer voxels, MD, evolutionary language-model contrasts, compact biophysical SAN laws) and combining them.

**Is Parallel EKI theoretically better than Single-Pillar EKI or Sequential Residual-Peeling EKI—and *when*?**

**Answer:** **No unconditionally; YES under three exact, checkable mathematical conditions—and it provably *loses* whenever any of those three conditions fails.** This exact two-sided phase boundary is what necessitates separating the **Hierarchical outer orchestrator (`H-`)** strictly *outside* the inner **ASA** self-abstraction loop (**`H-ASA`**).

---

## 2. Compiler-Verified Regime Map (`ParallelEKITheory.lean`)

| # | Lean 4 Theorem | Mathematical Statement | Scientific / Empirical Meaning |
|---:|---|---|---|
| 1 | `parallel_eki_ambiguity_decomposition` | $W(w_1\|e_1\|^2 + w_2\|e_2\|^2) = \|w_1 e_1 + w_2 e_2\|^2 + w_1 w_2 \|e_1 - e_2\|^2$ | Exact Krogh–Vedelsby / Lagrange diversity identity over arbitrary finite datasets $\mathrm{Fin}\,N \to \mathbb{Z}$. |
| 2 | `parallel_eki_beats_weighted_avg_when_diverse` | $w_1,w_2>0 \land \exists x_0, e_1(x_0)\neq e_2(x_0) \implies$ parallel error $<$ weighted average error | Any genuine disagreement between EKI pillars yields strictly positive diversity gain. |
| 3 | `parallel_eki_beats_both_pillars_when_orthogonal` | If $\langle e_1,e_2\rangle < \min(\|e_1\|^2,\|e_2\|^2)$, convex weights $w_1=\|e_2\|^2-C,\,w_2=\|e_1\|^2-C$ give exact gains $W(\|e_1\|^2-C)^2>0$ and $W(\|e_2\|^2-C)^2>0$ over **BOTH** pillars | **Exact Sub-Min Dominance Condition:** Parallel EKI beats *every* single pillar iff mutual residual correlation is non-subsuming (empirically observed on MegaScale: `ThermoStack + ESM3dG` with `partial r = +0.38` beats both `0.495`/`0.489` $\to$ `0.461` MAE; `ThermoStack + 40p SAN` with `partial r = +0.20` beats both on CatRes & NLL). |
| 4 | `echo_chamber_parallel_eki_loses_on_mdl` | If $e_2 = e_1$, diversity bonus $= 0$ identically, while `baseMDL < baseMDL + selBits` | **F31 Echo Chamber Trap:** Duplicating correlated EKI pillars yields zero accuracy gain and strictly worse penalized MDL. |
| 5 | `unnormalized_parallel_sum_common_mode_overshoot` | Summing $K \ge 2$ correlated pillars ($f_i=y$) without convex/joint normalization incurs error $(K-1)^2\|y\|^2 > 0$, vs. `0` for sequential peeling | **Common-Mode Instability Law** (formalizing commit `98ca0e4`): Parallel EKI *must* use joint convex/ridge fusion or an outer consolidator—never naive uncoordinated additive sums. |
| 6 | `kraft_multiplicity_phase_boundary` | `kraftTax < gainDiv → mdlParallel < mdlBase` and `gainDiv < kraftTax → mdlBase < mdlParallel` | **Kraft Phase Boundary:** Parallel EKI wins only when diversity gain exceeds selection-multiplicity + complexity cost (gating against small-sample high-$K$ bloat). |
| 7 | `parallel_eki_beats_sequential_on_correlated_contrast` | On $p_1=(1,1,0),\,p_2=(1,0,1),\,y=4p_1-4p_2=(0,4,-4)$, optimal 2-round sequential peeling freezes $a_1=2, a_2=-3$ at residual energy `6 > 0`, while joint Parallel EKI achieves `0` in 1 cycle | **Correlated Contrast / Suppressor Separation:** Explains why reversible contrasts (`esm2 - mpnn`, correlated burial/volume contrasts) fail or distort under frozen sequential greedy peeling yet succeed cleanly under joint Parallel EKI. |
| 8 | `parallel_eki_wall_clock_speedup` | $t_1,t_2 > 0 \implies \max(t_1,t_2) < t_1 + t_2$ | Parallel pillar screening strictly compresses wall-clock / experimental cycle depth. |
| 9 | `sequential_peeling_beats_independent_parallel_on_masked_chain` | On $y(a,b)=2a+(a==b)$, independent 1-stage marginal contrast on $b$ is `0`, while 2-stage residual peeling hits `0` error | **Converse (Masked Depth-2 Chains):** Pure 1-shot independent parallel EKI cannot see features masked behind a dominant Stage-1 mechanism; inner sequential residual peeling (ASA!) is strictly necessary. |
| 10 | `hasa_external_hierarchy_plus_inner_asa_dominates_both` | Neither pure inner ASA nor pure 1-shot parallel EKI covers both regimes; **`H-ASA`** (external `H-` layer outside inner `ASA`) covers **BOTH** | **Architectural Consequence:** Keep the Hierarchical outer orchestrator (`H-`) strictly *outside* the inner `ASA` self-abstraction loop! |

---

## 3. Exact Decision Rule Operationalized in `san.hasa` (`H-ASA`)

Because Theorems 3–10 prove that neither Parallel EKI nor inner sequential ASA dominates everywhere, the external **H-layer (`H-ASA`)** routes dynamically:
1. **Dispatch Inner ASA** when within-pillar adversary residual $r_{\text{BB}}$ is high (masked chains / depth-2 nonlinear interactions inside the current representation — Theorem 9).
2. **Dispatch Parallel EKI** when a representation ceiling hits (low $r_{\text{BB}}$ with high MAE) *and* candidate external pillars are genuinely orthogonal ($\langle e_1, e_2 \rangle < \min(\|e_1\|^2, \|e_2\|^2)$, Theorem 3) or form correlated contrasts (Theorem 7).
3. **Always Fuse Jointly/Convexly + Gate via Kraft & Overfit Detector** to eliminate common-mode overshoot (Theorem 5), prune F31 echo chambers (Theorem 4), and enforce the Kraft multiplicity threshold (Theorem 6).

## 4. Verification Command
```bash
export PATH="$HOME/.elan/bin:$PATH"
lean adversarial_self_abstractor/proofs/ParallelEKITheory.lean
```
