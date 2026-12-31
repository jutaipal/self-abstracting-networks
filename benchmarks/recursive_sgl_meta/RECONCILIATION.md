# Forensic Reconciliation of Independent SGL Pilot (`e27a8c94`) & `b9e65e5f`

## 1. Why `b9e65e5f` Had 30/30 Identical Predictive Errors With vs. Without Hypersphere Subtraction

Direct inspection of `b9e65e5f:benchmarks/self_abstracting_graph_language/gpu_executor.py` (lines 240–279) and `hasa_lang_learner.py` (lines 597–653) reveals the exact mathematical and implementation mechanism:

1. **Post-Execution Scalar Threshold Is Rank-Invariant (Lean Theorem 29):**
   `hypersphere_score_batch_gpu` computed `c_abs = |<u_b, r_c>|` *after* executing candidate subroutines, then applied a uniform scalar shrinkage `clean_energy_gain = max(0, c_abs - tau_graph)^2`. Because `max(0, x - tau)^2` is **strictly monotone increasing** for all `x > tau`, it **never alters the top-12 ranking** passed to `val_screen`.
2. **Redundancy with Held-Out `val_confirm` MDL Gate:**
   In both `HASA_Full_LangAndSearch_1x` (`enable_hypersphere=True`) and `Abl_NoHypersphere_1x` (`enable_hypersphere=False`), the exact same top-12 candidates reached `val_screen` and the exact same held-out `val_confirm` Two-Part MDL gate made acceptance decisions:
   - On `U1`–`U4` (linearly visible signals above noise), the winning candidate cleared both `tau_graph` and `val_confirm` identically in both arms (`0.1996`, `0.2520`, `0.8096`, `0.2040`).
   - On `U5` (pure noise null), `enable_hypersphere=True` zeroed `100%` before `val_screen`, while `enable_hypersphere=False` sent noise candidates to `val_confirm`, which rejected them identically (`0` terms, RMSE `1.0040`).
   - Moreover, an asymmetric early exit (`if not self.enable_hypersphere: break` at line 652) caused `Abl_NoHypersphere_1x` to evaluate *fewer* candidates on `U3` (`716.8` vs `1024`) and `U6` (`358.4` vs `1024`, `0.0928s` vs `0.2354s`)!
3. **Reconciliation & Resolution:**
   Scalar post-scoring thresholding (`b9e65e5f`) is **fundamentally different** from **Pre-Transform Raw-Space / Structured-Noise Hypersphere Subtraction** (`F46` / `HSS`). In [hypersphere_revisit.py](hypersphere_revisit.py), we isolate all 6 regimes causally and prove empirically & in Lean 4 exactly when hypersphere subtraction improves **discovery**, **predictive accuracy**, or **computational efficiency** — and when it fails or harms rare/weak genuine signals!

---

## 2. Reconciling Astra's Independent SGL Pilot (`e27a8c94`, `sgl-recursion-cost-pilot`)

Astra's pilot at `e27a8c94` tested 32 unseen 63-vertex bitset program bodies × 4 graph draws (`128` paired trials) under strict **all-in field-work accounting** (`setup + search <= 537,600`):

| Arm in `e27a8c94` | Solved (4.2k cap) | Setup Work | All-In Work | Solved (Shared Ceiling) | Key Lesson |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Fixed atoms` | `53/128` | `0` | `437,747` | `53` | Baseline elementary enumeration. |
| `Direct with one learned call (pair)` | `59/128` | `8,383` | `422,954` | `58` | Shallow Level-1 compression pays off cleanly. |
| **`Direct with nested calls (L2)`** | **`42/128`** | `8,383` | `412,566` | **`42`** | **Negative result:** Un-gated Level-2 nesting *hurt* (`42 < 53`, 6 wrong) via branching bloat (Lean Thm 31)! |
| **`Atoms with learned ordering`** | **`65/128`** | `8,383` | **`411,495`** | **`63`** | **Best overall in `e27a8c94`:** Learning search order over elementary atoms beat nested macros! |
| **`H-ASA chooses language` (`director`)** | `58/128` | **`938,426`** | `1,342,814` | **Exceeded budget!** | **Negative result:** Heavy counterfactual controller setup failed to amortize (Lean Thm 32)! |
| `G11` (2-register parity) & `G12` (1 query) | Solved via manual interventions | — | `81k–230k` (G11), `6.8k` (G12) | — | Proved memory & queries unlock impossible tasks, **but interventions were manually supplied, not learned!** |

### How This Branch (`recursive-sgl-meta-learner`) Reconciles & Advances Beyond `e27a8c94`
1. **We adopt Astra's exact all-in cost discipline:** Every level of learning (`setup_cost`: ordering + macro mining + writing-rule learning + meta-controller training) PLUS search, query, memory-register, and neural-residual costs are charged into one unified `TOTAL_COST`.
2. **We fix naive Level-2 nesting via a learned branching-cost gate (`L2_Gated`):** We reproduce `e27a8c94`'s negative finding (`Naive_Nested_L2` hurts via branching bloat!) and show that a learned **branching-bloat gate** (`saved_depth_work - lambda * branching_delta > 0`) keeps only high-amortization compositions while preserving learned ordering over elementary atoms.
3. **We close `e27a8c94`'s explicit "Open problem for the next experiment":** Instead of a `938k`-setup counterfactual director or manual G11/G12 interventions, we train a **lightweight (< 15k total setup work!) 5-way Meta-Remedy Policy** over opaque internal evidence features that **autonomously learns when to** `(1) change representation`, `(2) introduce memory`, `(3) acquire a distinguishing query`, `(4) increase search`, or `(5) retain a neural residual` — tested on a mixed suite of genuinely unfamiliar opaque tasks against `Flat_1x`, `Flat_EqualTotalBudget`, `Naive_Nested_L2`, `Learned_Order_Only`, and `Best_Fixed_Remedy`!
