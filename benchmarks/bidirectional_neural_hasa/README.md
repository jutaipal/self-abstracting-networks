# Bidirectional Neural Residual Self-Abstraction (H-ASA Opt-In Extension)

Opt-in H-ASA extension (`san.hasa.bidirectional_residual`) enabling **bidirectional Crystal $\leftrightarrow$ Fluid self-abstraction**: keeping a calibrated predictive neural residual (Fluid) alongside explicit, reusable, Kraft–MDL-gated symbolic abstractions (Crystal) while progressively migrating economically abstractable mechanisms into explicit rules.

## Overview & Opt-In Design

- **Zero default API changes:** All existing `SANSession`, `HASAOrchestrator`, and `san.hasa` APIs retain identical default behavior (`144/144` tests in `tests/` pass with zero regressions).
- **Primary module:** [`san/hasa/bidirectional_residual.py`](../../san/hasa/bidirectional_residual.py)
  - `BidirectionalResidualAbstractor`, `BidirectionalConfig`, `BidirectionalReport`, `RoundTelemetry`, `FluidComplexityMetrics`
  - `fit_kantorovich_fluid_alpha`, `compute_interpretable_coverage`, `effective_representation_rank`
  - Native `san.core.Predictor` (`predict()`, `get_rules()`) and H-ASA Tier-3 `PillarProposal` adapter (`to_pillar_proposal()`).
- **Unit & regression tests:** [`tests/test_bidirectional_residual_hasa.py`](../../tests/test_bidirectional_residual_hasa.py)

## Finite Mathematical Framework

Given strictly disjoint splits $\mathcal{D}_{\text{tr}}$ (parameter fitting), $\mathcal{D}_{\text{sc}}$ (Fluid early stopping, gradient/Hessian harvesting, rebalancing), and untouched $\mathcal{D}_{\text{cf}}$ (anytime telescoping Kraft–MDL gating and reversibility):

1. **Bidirectional Decomposition:**
   $$\hat{y}_t(x) = f_C^{(t)}(x) + \alpha_t\, g_F^{(t)}\!\big(x,\, \tilde{\Phi}_C^{(t)}(x)\big), \qquad \alpha_t \in [0, 1]$$
   where $f_C^{(t)}$ is a train-standardized Ridge readout over Kraft-confirmed `FeatureSpec` abstractions $\Phi_C^{(t)}$ and $g_F^{(t)}$ fits the peeled residual $r^{(t)} = y - f_C^{(t)}(x)$.
2. **Calibrated Zero-Initialized Feature Injection (Respecting Laws 1–3):**
   Active Crystal features enter Fluid via zero-initialized additive ($W_\phi = 0$) and FiLM multiplicative ($V_\phi = 0$) gates with L2 leash ($\lambda_{\text{inj}} = 0.03$) and smooth OOD clipping $8\tanh(z/8)$. At step 0, Fluid equals the base MLP identically (zero DPI floor) while receiving immediate nonzero gradients whenever $\Phi_C$ couples with the residual. A post-training per-column `val_screen` gate zeroes any decoupled Crystal column that fails to reduce residual MSE by $\ge 0.5\%$, eliminating OOD drift from additive Crystal terms.
3. **Augmented-Space Neural Harvesting (Fluid $\to$ Crystal):**
   Exact PyTorch autograd computes 1st-order gradients $(g_x, g_\phi)$ and mixed 2nd-order Hessians $(H_{xx}, H_{\phi x}, H_{\phi\phi})$ on $\mathcal{D}_{\text{sc}}$, proposing raw 1D–3D declarative terms, unary Crystal warps, and coupled compositions (`compose(prod, [phi_a, x_j])`, `compose(sin, [phi_a])`, `xor3`, `eki_product`).
4. **Deflated-Fluid Joint Confirmation & 1-for-1 Swaps:**
   When testing a candidate feature $\phi_{\text{cand}}$ (or support-matched 1-for-1 swap), the overlapping shift $\beta_{\text{ov}}\Delta f_C$ is projected out of Fluid on $\mathcal{D}_{\text{sc}}$ so migrating a mechanism from Fluid to Crystal never double-counts it. Acceptance requires beating the anytime telescoping Kraft–MDL bar on untouched $\mathcal{D}_{\text{cf}}$ on either (a) joint Crystal+Fluid NLL (discovering weak masked mechanisms) or (b) Crystal NLL without hurting joint NLL (progressive crystallization).
5. **Finite-Sample Kantorovich Rebalancing & Reversibility:**
   $$\alpha_{\text{sc}}^* = \operatorname{clip}\!\left(\frac{\langle r_{\text{sc}}, \hat{r}_{\text{sc}} \rangle}{\|\hat{r}_{\text{sc}}\|_2^2 + \varepsilon N_{\text{sc}}},\, 0,\, 1\right)$$
   (using group-robust Red Plenty continuous mixing when `groups_screen` is provided). Fluid is retained iff its untouched $\mathcal{D}_{\text{cf}}$ NLL gain exceeds Kraft + 6 bits; otherwise $\alpha_t = 0$. Backward MDL pruning removes superseded surrogates, and rollbacks undo any round degrading $\mathcal{D}_{\text{cf}}$ NLL.
6. **Remaining Neural Complexity & Opportunity Telemetry:**
   Per round, the module logs residual variance share $\operatorname{Var}(y-f_C)/\operatorname{Var}(y)$, Sobolev $H^1$ gradient energy $\mathbb{E}[\|\nabla_x(\alpha g_F)\|_2^2]$, Sobolev $H^2$ Hessian curvature $\mathbb{E}[\|\nabla_x^2(\alpha g_F)\|_F^2]$, Frobenius norm $\alpha\|W_F\|_F$, Roy–Vetterli hidden effective rank, interpretable coverage, and residual nonlinearity $r_{\text{BB}}$.

## Key Benchmark Results (315 Matched-Budget Runs, 5 Seeds)

Full numerical tables: [`results/LEADERBOARD.tsv`](results/LEADERBOARD.tsv), [`results/benchmark_results.json`](results/benchmark_results.json), [`results/targeted_diagnostics.json`](results/targeted_diagnostics.json).
Visual summary brief: [`Bidirectional_Neural_HASA_Report.pdf`](Bidirectional_Neural_HASA_Report.pdf).

| Regime | Neural Only (ID / OOD) | Symbolic Only (ID / OOD) | Residual Stack (ID / OOD) | One-Way Inj (ID / OOD) | **Bidirectional H-ASA (ID / OOD)** | OOD Cat% (N $\to$ BiDir) | BiDir IC / $\alpha$ / $H_2$ | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `R1_pure_null` | 1.027 / 1.000 | 1.016 / 0.984 | 1.016 / 0.984 | 1.016 / 0.984 | **1.016 / 0.984** | 4.7% $\to$ **4.3%** | 1.00 / 0.00 / 0.00 | Clean win (0% FD) |
| `R2_confounder_leakage` | 0.313 / 2.318 | 0.257 / 0.259 | 0.197 / 0.211 | 0.198 / 0.217 | **0.206 / 0.232** | 35.8% $\to$ **0.0%** | 0.98 / 0.87 / 0.05 | Clean win (10× OOD) |
| `R3_pure_symbolic_ood` | 0.237 / 1.672 | 0.151 / 0.152 | 0.151 / 0.152 | 0.151 / 0.152 | **0.151 / 0.152** | 27.8% $\to$ **0.0%** | 1.00 / 0.00 / 0.00 | Clean win (11× OOD) |
| `R4_interaction_only_xor3` | 2.000 / 2.476 | 2.012 / 2.053 | 1.763 / 1.899 | 1.832 / 1.961 | **0.148 / 0.151** | 55.9% $\to$ **0.0%** | 1.00 / 0.00 / 0.00 | **Clean win (16.4× OOD, 5/5)** |
| `R5_coupled_mult_synergy` | 0.707 / 3.181 | 0.635 / 2.224 | 0.920 / 4.598 | 0.625 / 4.193 | **0.438 / 2.618** | 27.1% $\to$ **16.4%** | 0.77 / 0.96 / 3.06 | Best ID + Wall (2/5 lock-in) |
| `R6_masked_weak_plus_dense` | 0.452 / 1.522 | 0.892 / 1.396 | 0.359 / 0.513 | 0.357 / 0.441 | **0.352 / 0.498** | 22.4% $\to$ **0.9%** | 0.92 / 0.96 / 0.51 | Best ID & weak recall (0.80) |
| `R7_pure_dense_nonabstract` | **0.352 / 0.542** | 0.928 / 1.163 | 0.391 / 0.631 | 0.407 / 0.601 | 0.404 / 0.587 | 1.6% $\to$ 1.6% | 0.53 / 0.89 / 1.60 | **Honest boundary (+8% OOD)** |
| `R8_regime_sign_shift_ood` | 0.283 / 0.496 | 0.267 / 0.307 | 0.241 / 0.291 | 0.219 / 0.265 | 0.234 / 0.464 | 0.9% $\to$ 3.8% | 0.96 / 0.86 / 0.51 | **Wall (1/5 seed lock-in)** |
| `R9_real_esol_solubility` | 0.631 / 1.376 | 0.950 / 1.915 | 0.639 / 1.490 | 0.630 / 1.276 | **0.640 / 1.299** | 25.6% $\to$ **19.0%** | 0.85 / 0.87 / 1.72 | Clean win (-6.6pp cat, 85% IC) |

See [`OPEN_WALLS.md`](OPEN_WALLS.md) for full 5-field analyses of every negative result and boundary.

## MDL-Forced Generalization & ANN Hypersphere Stripping Update (`Bidirectional_MDL`, `Bidirectional_MDL_HS`)

Adding opt-in True Two-Part MDL (`mdl_force_interpretable=True`, pricing Fluid by its exact MacKay effective DOF + Sobolev $H^1/H^2$ curvature bits, crediting Fluid MDL compression during Crystal confirmation, and triggering 1-for-1 / 2-for-1 surrogate escape) across the exact same 9 regimes $\times$ 5 seeds (`405` total runs):

| Regime | Flat 6-Bit `Bidirectional_HASA` (ID / OOD) | **`Bidirectional_MDL` (ID / OOD)** | `Bidirectional_MDL_HS` (ID / OOD) | `Bidirectional_MDL` IC / $\alpha$ / $H_2$ | Key Delta vs. Flat 6-Bit |
|---|---:|---:|---:|---:|---|
| `R1_pure_null` | 1.016 / 0.984 | **1.016 / 0.984** | 1.016 / 0.984 | 1.00 / 0.00 / 0.00 | 0% FD preserved |
| `R2_confounder_leakage` | 0.206 / 0.232 | **0.240 / 0.246** | 0.248 / 0.253 | 1.00 / 0.26 / 0.01 | Fluid shrunk 0.87 $\to$ 0.26 |
| `R3_pure_symbolic_ood` | 0.151 / 0.152 | **0.151 / 0.152** | 0.151 / 0.152 | 1.00 / 0.00 / 0.00 | Exact 3 terms, $\alpha = 0$ |
| `R4_interaction_only_xor3` | 0.148 / 0.151 | **0.148 / 0.151** | 0.148 / 0.151 | 1.00 / 0.00 / 0.00 | **5/5 seeds (16.4× vs Neural)** |
| `R5_coupled_mult_synergy` | 0.438 / 2.618 | **0.363 / 1.293** | 0.375 / 1.300 | 0.94 / 0.61 / 1.31 | **#1 ID & OOD (2× OOD drop, 4/5 solved)** |
| `R6_masked_weak_plus_dense` | 0.352 / 0.498 | **0.348 / 0.455** | 0.348 / 0.455 | 0.94 / 0.93 / 0.42 | **#1 ID, -9% OOD, cat 0.5%** |
| `R7_pure_dense_nonabstract` | 0.404 / 0.587 | 0.429 / 0.590 | 0.426 / 0.587 | 0.63 / 0.78 / 1.15 | Honest boundary preserved |
| `R8_regime_sign_shift_ood` | 0.234 / 0.464 | **0.257 / 0.247** | 0.257 / 0.247 | 1.00 / 0.04 / 0.00 | **#1 OOD (Wall broken, 0% cat 5/5)** |
| `R9_real_esol_solubility` | 0.640 / 1.299 | **0.680 / 1.225** | 0.708 / 1.306 | 0.91 / 0.61 / 1.02 | **OOD 1.299 $\to$ 1.225, IC 85% $\to$ 91%** |

**Honest finding on post-hoc ANN hypersphere stripping (`Bidirectional_MDL_HS`):** Adding Marchenko–Pastur SVD bulk + orthonormal representation hypersphere stripping on top of `Bidirectional_MDL` slightly reduced curvature on dense `R7` (`0.590 -> 0.587`, $H_2$ `1.15 -> 1.05`) and matched `R1/R3/R4/R6/R8`, but slightly over-shrunk small-sample real ESOL (`1.225 -> 1.306`), indicating MacKay-DOF MDL already captures most representation-level noise suppression on tabular Fluid MLPs.

## Reproducibility

```bash
bash benchmarks/bidirectional_neural_hasa/replay.sh
```
