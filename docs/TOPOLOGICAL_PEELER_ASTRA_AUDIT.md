# Astra Audit & Discovery/Verification Re-Architecture of the Topological Peeler

## 1. Machine-Verified Lean 4 Guarantees ([DiscoveryVerificationPeelerTheory.lean](../adversarial_self_abstractor/proofs/DiscoveryVerificationPeelerTheory.lean))
All **10/10 theorems** compile with `/home/agy/.elan/bin/lean -DwarningAsError=true` (`0` sorry, `0` custom axioms):
1. **`indistinguishable_recall_forces_false_positives`:** Among $k$ hypotheses indistinguishable to Layer 1 (exactly one true in each world), guaranteeing recall $\ge 1 - \delta$ in every world **necessarily forces expected exploratory false positives $\ge (k - 1)(1 - \delta)$**.
2. **`retention_budget_worst_case_recall_bound`:** Any expected retention budget $B$ imposes **worst-case recall $\le B / k$**.
3. **`unequal_cost_false_positive_cost_bound`:** Under per-hypothesis verification costs $c_i$, guaranteeing recall $\ge 1 - \delta$ forces expected false-positive verification cost $\ge \left(\sum_{j \neq w} c_j\right)(1 - \delta)$.
4. **`complementary_pair_budget_recall_bound`:** For $P = \binom{k}{2}$ indistinguishable complementary pairs (e.g., XOR $x_i \cdot x_j$ with zero marginals), pair budget $B$ caps worst-case pair recall at $\le B / P$.
5. **`hierarchical_final_fwer_without_early_rejection` (Reconsidered GIGO Composition!):** Replaces the earlier `TopologyPrefilterTransferTheory.lean` Theorem 8 assumption of perfect early Layer-1 rejection. Proves that **even if Layer 1 passes arbitrary exploratory false positives**, Layer-2 union-bound calibration (`alpha / M_cap`) guarantees final-layer $\mathrm{FWER} \le \alpha$ under **arbitrary hypothesis dependence**.
6. **`holdout_budget_strictly_tightens_adaptive_tax` & `adaptive_same_data_fwer_bound`:** Formally separates same-data adaptive selection (must pay full universe $M_{\text{total}}$) from independent holdout verification (`val_confirm`, pays only retained budget $B < M_{\text{total}}$).
7. **`reversible_peeling_exact_reconstruction`, `unpeel_restores_component_to_residual`, & `dormant_pool_conserves_all_hypotheses`:** Exact additive conservation ($\sum S_j + R = X$), reversible unpeeling, and `100%` reachability via the dormant hypothesis pool.

---

## 2. Code Audit Findings & Fixes in [topology.py](../san/hasa/topology.py)

| Audit Target | Bug Found in Earlier Peeler | Fix Applied & Counterexample Verified |
|---|---|---|
| **Tied-rank handling** (`_rank_gauss`) | `np.argsort(X[:, j])` broke ties in row-index order, creating **`r > 0.65` fake correlation** between two completely independent 90%-zero binary features! | Exact **midrank (average-rank)** tie grouping (`|r| < 0.20`, verified in `test_audit_fix1`). |
| **Sequential non-orthogonal projections** | Projecting out each manifold from `Xs_orig` independently re-introduced components along previously peeled manifolds and discarded data irreversibly. | Cumulative strictly orthonormal basis `U_cum` (`U_cum^T U_cum = I` to `1e-8`), exact reversible `reconstruct() == X_std` (`< 1e-10`), and `unpeel(manifold_id)` (`test_audit_fix2`). |
| **Premature rejection of independent / jointly predictive features** | Pure unsupervised $X$-peeling permanently dropped i.i.d. features `x0, x1, x2` even when $y = 2 x_0 x_1 + 1.8 x_2$! | `ReversibleTopologicalPeeler` keeps all non-peeled features in `dormant_indices_` and runs **adversarial discarded-information recovery** (`recover_from_dormant`) scanning 1D + 2D complementary pairs (`x_i * x_j`, `|x_i - x_j|`) on train/screen and gating on untouched `val_confirm` (`test_audit_fix3`: recovers both `(0, 1)` and `(2,)`, while holding pure-noise FWER `<= 2/20`). |
| **Decorative topology** | Measured `beta_0, beta_1, topological_form` were only logged, never directing downstream abstraction. | Added `fit_topology_directed_generators` / `generate_topology_directed_features` mapping rings (`beta_1 >= 1` / hollow) $\to$ `(r, r^2, cos, sin)`, splintered shards (`beta_0 >= 2`) $\to$ shard proximities, convex clusters $\to$ PCs, sparse 1D $\to$ `(|x|, log1p(|x|))` (`test_audit_fix4`). |
| **Recursive representation peeling** | Only applied to raw input `X`. | Verified recursively on a 10-specialist representation matrix `Z_rep` (peels echo clusters A & B, rescues isolated orthogonal specialist `7` from dormant pool). |

---

## 3. Verified Guarantees vs. Exploratory Heuristics (Explicit Separation!)

- **Formally Verified Guarantees (Lean 4):**
  - Lower bounds on exploratory false positives (`(k - 1)(1 - δ)`), retention-budget recall (`≤ B/k`), weighted verification cost, and complementary pair budgets.
  - Final-layer FWER $\le \alpha$ under arbitrary dependence **without** assuming perfect early rejection (when Layer 2 uses valid independent holdout `val_confirm` over retained budget $B$ or full adaptive universe $M_{\text{total}}$).
  - Exact reversible additive reconstruction (`∑ S_j + R = X`) and `100%` dormant pool reachability.
- **Exploratory Heuristics (Empirically Tested, NOT Formally Guaranteed):**
  - Layer-1 unsupervised peeling (`Holm` / `BH-FDR` + Fisher-z / D'Agostino–Pearson asymptotic p-values).
  - `generate_topology_directed_features` (explicitly tagged `is_exploratory_heuristic = True` — must always pass downstream Layer-2 verification!).
  - Greedy pair screening (`max_dormant_for_pairs = 24`) inside `recover_from_dormant`.

---

## 4. Genuinely Unresolved Problems Left for Stronger Models
1. **Higher-Order ($k \ge 3$) Complementary / Delocalized Mechanisms Under Finite Budget:** `recover_from_dormant` handles 1D and 2D complementary pairs (`O(d^2)`), but 3-way or global parity mechanisms (`x_0 * x_1 * x_2`, cf. `M3_DELOCALIZED_WITNESS`) have $\binom{d}{k}$ pairs and hit the `B / C(d, k)` recall wall unless guided by active counterfactual queries or nonlinear residual critics.
2. **Exact Finite-Sample Non-Asymptotic Calibration at Very Small $N$:** Our Layer-2 union bound holds under arbitrary dependence *given* valid marginal p-values $P(p_i \le t) \le t$. Upgrading `recover_from_dormant` to midrank `_rank_gauss` on both `v_cf` and `r_cf` eliminated the heavy-tailed product (`x_i * x_j`, kurtosis = 6) FWER inflation (`3/20 → ≤ 2/20`), while exact finite-sample permutation/conformal p-values remain preferable when confirm sample size $N < 30$.
3. **Adaptive Multi-Round Holdout Reuse:** Using the same `val_confirm` repeatedly across many unpeel/recover cycles breaks holdout independence unless budgeted with an anytime telescoping Kraft schedule (`w_t = 1/(t(t+1))`) or differential-privacy reusable holdout (Thresholdout).
4. **Formal Proof of Topology-to-Abstraction Optimality:** Proving *when* measured Vietoris–Rips $(\beta_0, \beta_1)$ provably reduces downstream sample complexity (beyond exploratory heuristic evidence) remains open.
