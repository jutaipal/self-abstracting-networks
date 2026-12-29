# Stage 3 Report: Unified API Integration of Laws 2–3 & Cross-Domain Symbolic Reasoning Benchmark

**Branch:** `inference-time-self-abstraction` (paired with `unified-self-abstractor-api@5ca4a56`)  
**Date:** 2026-12-29  
**Artifacts:**
- Benchmark script: [`benchmark_stage3_symbolic_reasoning.py`](benchmark_stage3_symbolic_reasoning.py)
- Raw results JSON: [`runs/stage3_symbolic_reasoning/stage3_symbolic_results.json`](runs/stage3_symbolic_reasoning/stage3_symbolic_results.json)
- Plot generator: [`plot_stage3_symbolic_and_api.py`](plot_stage3_symbolic_and_api.py)
- Visually verified figure: [`figures/stage3_symbolic_and_unified_api.png`](figures/stage3_symbolic_and_unified_api.png) ([PDF](figures/stage3_symbolic_and_unified_api.pdf))
- Unified API integration: `origin/unified-self-abstractor-api` commit `5ca4a56` (`adversarial_self_extraction/core/engine.py`, `self_abstractor_api.py`, `test_unified_self_abstractor_api.py`)

---

## 1. Unified API Upgrades (`unified-self-abstractor-api@5ca4a56`)

To bridge our formal theory (`WormholeFluidAndRoleTheory.lean`, 58 Lean 4.37.1 theorems) into the shared `unified-self-abstractor-api` branch without violating its strict bit-for-bit default-invariance contract, we shipped two opt-in / reusable capabilities:

1. **Opt-in Law 2 Zero-Val-Peeking Telescoping Kraft Warp Gate (`warp_gate="kraft"`, `warp_kraft_alpha=0.05`):**
   - Defaults to `warp_gate="fixed"`, keeping `test_bit_for_bit_default_invariance` **100% bit-for-bit identical**.
   - Under `warp_gate="kraft"`, `warp_landscape_homotopy` runs all tilted recruitment and internal Sleep compression strictly on an internal 80/20 split of `train_samples` (**zero `val_samples` peeking**), refits surviving rules on full `train_samples`, and evaluates the single unwound crystallized endpoint ($K_{\mathrm{out}} = 1$) once on untouched `val_samples` against Law 2's anytime telescoping Kraft threshold:
     $$\tau_{\mathrm{Kraft}}(K_{\mathrm{out}}, k; \alpha) = \log_2\!\left(\frac{2 K_{\mathrm{out}} k (k + 1)}{\alpha}\right), \qquad u_k = \frac{1}{k(k+1)}.$$
   - The same telescoping surcharge guards `wormhole_pair_emerge` and enforces a post-shatter Kraft rollback guard for destructive `warp=11` against `pre_warp_checkpoint`.
2. **Reusable Domain-Agnostic `ZeroLabelCollisionRouter` (Wall 4 + Law 3):**
   - Exported from `self_abstractor_api.py` with exact Law 3 symmetric clash $S_{\mathrm{clash}}(c) = \sum_j |c_j| - |\sum_j c_j| = 2\min(C_+, C_-)$, unsupervised SignedAutoseed $n$-gram crater surprise, predictive entropy, robust median/MAD signal combination, and finite-sample conformal clean-null threshold calibration (`fit_calibration(clean_scores, alpha=0.05)`).
3. **Verification:** All **15/15** tests in `test_unified_self_abstractor_api.py` pass (`test_bit_for_bit_default_invariance`, `test_warp_gate_kraft_null_safety_and_barrier_recovery`, and `test_zero_label_collision_router_clash_and_calibration`).

---

## 2. Cross-Domain Non-Biological Symbolic Reasoning Benchmarks

To verify that Laws 1–3 and Wall 4 transfer beyond genomics, proteomics, and music to **pure symbolic / algorithmic reasoning** (zero biology), we evaluated three orthogonal tasks.

![Stage 3 Symbolic Reasoning and Live Unified API Results](figures/stage3_symbolic_and_unified_api.png)

### Task 3A — Hidden `k`-XOR Parity + Rare 4-Bit Switch (Law 1 + Law 2)

- **Setup:** $d = 24$ uniform binary inputs ($N_{\mathrm{tr}}=6000, N_{\mathrm{va}}=1500, N_{\mathrm{te}}=2000$, 3 seeds), target
  $$y(x) = 2.4\,\mathrm{XOR}_3(x_2, x_7, x_{13}) + 1.9\,\mathrm{XOR}_3(x_4, x_{11}, x_{19}) + 3.2\,\mathbf{1}[x_0=x_5=x_9=x_{16}=1] + \varepsilon,\quad \varepsilon \sim \mathcal{N}(0, 0.5^2).$$
  All 1-variable and 2-variable correlations with both 3-bit XOR parities are identically zero, while the 4-bit AND fires on only $6.25\%$ of inputs (out of $\binom{24}{4}=10{,}626$ quadruplets).

| Model | Overall Test $R^2$ | Rare 4-AND $R^2$ | Rare 4-AND MAE | Catastrophic Err (`\|e\| > 2`) | Params | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Additive_Ridge_Ceiling` | `+0.0133` | `-0.5210` | `2.65` | `51.1%` | `25` | Explicit additive ceiling (blind to XOR & 4-AND) |
| `Greedy_2Way_Crystal` | `-0.0088` | `-0.1636` | `2.58` | `52.7%` | `301` | All 24 main + 276 pairwise products; still blind |
| `Blackbox_MLP` | `+0.9696` | `+0.9591` | `0.50` | `0.0%` | `19,841` | Accurate opaque baseline |
| **`FluidWormhole_PureSymbolicCrystal`** | **`+0.9755`** | **`+0.9719`** | **`0.41`** | **`0.0%`** | **`4`** | **`4,960x` smaller; `3.00/3` exact atoms, `0.00` false** |
| **`FluidWormhole_CrystalPlusTail`** | **`+0.9755`** | **`+0.9719`** | **`0.41`** | **`0.0%`** | **`4`** | **Problem-2 Kraft switch keeps `0` residual fluid params** |

- **Exact Symbolic Recovery (all 3 seeds):** `['XOR(2, 7, 13)', 'XOR(4, 11, 19)', 'AND(0, 5, 9, 16)']` (`3.00/3` true atoms, `0.00` false atoms) after completely **dropping** the train-only Fluid MLP wormhole and gating the single unwound symbolic program ($K_{\mathrm{out}}=1$) once on untouched validation data under Law 2.
- **20x Label-Permuted Null Control:** **`0.0%` FWER (`0/20` false accepts, `0` extracted rules, `max ΔMDL = +0.0b`)**.
- **Methodological Lesson Logged:** Truncating 4-variable cliques by raw pairwise Hessian sum initially caused the high-variance 3-XOR cliques to mask the rare 6.25% 4-AND clique (`2/3` recovery, approximated by three 3-AND sub-atoms). Removing raw-Hessian truncation over the compact Fluid-extracted active variable set ($m=11 \implies \binom{11}{4}=330$ vs $\binom{24}{4}=10{,}626$) immediately yielded exact `3/3` recovery across all seeds.

### Task 3B — Nested Dyck-2 + Arithmetic AST Verification (Wall 4 + Law 3)

- **Setup:** Length-25 expressions over 8 tokens `(`, `)`, `[`, `]`, `a`, `+`, `*`, `!` ($N_{\mathrm{tr}}=4000, N_{\mathrm{va}}=1200, N_{\mathrm{te}}=2500$; 60% valid nested expressions, 40% subtle algorithmic faults: cross-bracket swaps `[ ( a ] )`, rare operator syntax faults, and closure clashes).
- **Tier-0 Fast Crystal:** 71-parameter local 2-gram + global bracket-count logistic verifier (`Overall Err = 25.68%`, `Catastrophic False-Accept = 25.68%`, `Cross-Bracket Err = 100.00%`).
- **Tier-1 Heavy Solver:** Exact pushdown automaton + recursive AST verifier (`0.00%` error).

| Zero-Label Router | AURC ($\downarrow$) | Err @ 20% | Catastrophic FA @ 20% | Err @ 30% | Cross-Bracket Err @ 20% |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Random_Router` | `0.1326` | `20.68%` | `20.68%` | `18.40%` | — |
| `Entropy_Only` | `0.0883` | `15.08%` | `15.08%` | `13.04%` | `84.0%` |
| `ZeroLabel_RawOOD` (ablation) | `0.0888` | `17.96%` | `17.96%` | `9.12%` | — |
| **`ZeroLabelCollisionRouter` ($p_{T0}$-gated)** | **`0.0783`** | **`14.44%`** | **`14.44%`** | **`8.76%`** | **`78.0%`** |
| `Oracle_UpperBound` | `0.0331` | `5.68%` | `5.68%` | `0.00%` | — |

- **Key Diagnostic Discovery (Confidence-Weighted Blind-Spot Collision):** Our ablation `ZeroLabel_RawOOD` exposed a subtle failure mode of naive unsupervised OOD routing: raw 3-gram craters fired strongest on easy faults (`a + ! a`) that Tier-0 **already rejected** with $p_{T0} \approx 0$, wasting the top ~15% of Tier-1 escalation budget on zero-error inputs. Weighting unsupervised structural signals by Tier-0's own acceptance probability ($p_{T0}\cdot S_{\mathrm{crater}}$, $p_{T0}\cdot S_{\mathrm{nest}}$ — still **100% zero labels!**) targets silent Tier-0 false acceptances directly, cutting AURC from `0.0883` (`Entropy_Only`) to **`0.0783`** and cutting Err@30% by **`32.8%`** (`13.04% -> 8.76%`).
- **Zero-Label Conformal Calibration ($\alpha = 0.05$):** Clean valid-expression null abstention = **`4.38%`** ($\le 5\%$), while catching **`68.5%`** of silent false acceptances without using a single label!

### Task 3C — Live End-to-End Unified API Law 2 Verification (`warp_gate="fixed"` vs `"kraft"`)

- Running `run_self_abstractor(..., mode="generative", stage="escape", warp=8, warp_type="landscape")` directly from `unified-self-abstractor-api@5ca4a56`:
  - **20x Standard Stationary Null:** `fixed_LW_FWER = 0.0%` vs `kraft_LW_FWER = 0.0%`.
  - **20x Low-Cost Stress Null (`code_bits=1.0, param_bits=0.5, selection_margin_bits=0.5`):** `fixed_LW_FWER = 0.0%` vs `kraft_LW_FWER = 0.0%`. *(Honest empirical note: in the discrete `_ToyAdapter`, the neural discriminator AUC gate already suppresses most uniform-noise warps; Law 2's empirical FWER gap is largest in continuous/high-candidate weak-barrier regimes, as demonstrated in Stage 2's `verify_law2_warp_accounting.py`: `36.0%` unguarded & `26.0%` val-peeking Kraft vs `0.0%` zero-val-peeking Kraft.)*
  - **10x Masked Rare-Tail Barrier (20% coupled rare tail masked by dominant majority rule):** **`warp_gate="kraft"` preserves 100% of barrier-escape power** — **`90%` recovery (`9/10`), mean unwarped $\Delta\mathrm{MDL} = +90.0\text{ bits}$, rare-tail NLL drop $= +8.90\text{ bits}$**, matching `warp_gate="fixed"` (`90%`, `+90.0b`, `+8.90b`) while closing validation-peeking inside `warp_landscape_homotopy` with an anytime FWER guarantee.
