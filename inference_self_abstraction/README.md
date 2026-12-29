# Inference-Time Self-Abstraction (`inference-time-self-abstraction`)

Extending `self-abstracting-networks` and `autoseed` from **offline training-time abstraction** to **online Inference-Time Self-Abstraction (ITSA)**: running inside a cheap compressed abstraction $Z = \phi(X)$ until an encountered inference collision (concrete invariant contradiction, signed `Autoseed-Anomaly` / negative shoulder, dormant ick hit, or collective prequential surprise) triggers reversible, anchor-preserving local de-abstraction and MDL-guarded episode consolidation.

> **Scope & prior-art notice:** All underlying mathematical ingredients (CEGAR, AGM belief revision, Lakatosian concept revision, prequential coding / online MDL, predictive coding / abduction, Test-Time Training, and signed Autoseed parallel-slope curvature) are established prior art. No claims of standalone mathematical novelty or universal superiority are made. Positive, mixed, and negative results are preserved in full below and in [`OPEN_WALLS.md`](OPEN_WALLS.md).

![ITSA Theory and Benchmarks](figures/itsa_theory_and_benchmarks.png)

---

## 1. Formal Theory (42 Machine-Checked Lean 4.37.1 Theorems)

Verified with **zero external dependencies, zero `sorry`, zero warnings, standard axioms only** across [`proofs/InferenceSelfAbstraction.lean`](proofs/InferenceSelfAbstraction.lean) (**24 theorems**, [`THEORY.md`](THEORY.md)) and [`proofs/PingPongAndFluidCrystal.lean`](proofs/PingPongAndFluidCrystal.lean) (**18 theorems**, [`MATH_PROBLEMS_SOLVED.md`](MATH_PROBLEMS_SOLVED.md)):

- **ITSA Foundations (`InferenceSelfAbstraction.lean`, 24 theorems):** Information-theoretic necessity (Thms 1–4), resource-rational compute–risk optimality (Thms 5–7), anchor-preserving local splits & wormhole bridge (Thms 8–11), $n=1$ noise wall & collective prequential MDL (Thms 12–17), signed `Autoseed-Anomaly` & context conditioning (Thms 18–21), and exact collapses (Thms 22–24).
- **Optimal Ping-Pong Stopping & Fluid-vs-Crystal Routing Law (`PingPongAndFluidCrystal.lean`, 18 theorems):**
  1. **Anytime Ping-Pong Kraft Guard:** Exact telescoping sum $\sum_{t=1}^T \frac{1}{t(t+1)} = \frac{T}{T+1} < 1$ yields the zero-constant-gap Gaussian selection surcharge $s_t = \log_2(2 M_t / (\alpha w_t))$ (`0.6%` FWER at $\alpha = 5\%$ across 500 null 20-round trajectories vs `9.2%` per-round Bonferroni and `100%` fixed $z \ge 2.5$), exact 4-way controller (`CERTIFIED_DONE`, `CONTINUE_PINGPONG`, `EXIT_TO_INNOVATE`, `ARCHIVE_DORMANT`), and exact iff dominance/collapse laws.
  2. **Closed-Form Fluid-vs-Crystal MDL Phase Transition:** For an $s$-sparse shift in dimension $d$ with episode SNR $S = m\mu^2/\sigma^2$, Crystal strictly beats Fluid iff $\frac{d}{2}\log_2(1 + S/d) - \frac{s}{2}\log_2(1 + S/s) > \log_2 d + \log_2\binom{d}{s}$, proving a unique critical SNR $S^*(s, d)$ (`29/30 = 96.7%` agreement with finite-sample prequential Bayes across a $6 \times 5$ Monte Carlo grid in [`verify_fluid_crystal_phase.py`](verify_fluid_crystal_phase.py); see [`figures/fluid_crystal_and_pingpong_theory.png`](figures/fluid_crystal_and_pingpong_theory.png)).
  3. **Honest Open Generalizations (Walls 5 & 6 in [`OPEN_WALLS.md`](OPEN_WALLS.md)):** Tighter correlated trajectory bounds beyond union/Kraft, and non-isotropic / singular Watanabe RLCT crossover for nonlinear networks.

![Fluid-vs-Crystal MDL Phase Diagram & Anytime Ping-Pong Guard](figures/fluid_crystal_and_pingpong_theory.png)

---

## 2. Empirical Results (Full F45 Multi-Metric Scoreboard)

### Track 1 — Controlled Synthetic Benchmarks (`results/track1_synthetic_itsa.json`)

- **Track 1A (Zero-Label Statistical CEGAR, 5 seeds):** Coarse abstraction misses a rare (6%) masked XOR rule (`rare_cat = 100%`, `R² = 0.618`, `NLL = 9.045b`). Zero-label concrete-invariant `CEGAR-ITSA` cuts `rare_cat` to **`0.0%`**, matches always-expanded accuracy (`R² = 0.971`, `NLL = 0.048b`), and uses **`1.69×` compute vs `7.00×` (`4.1×` cheaper)**.
- **Track 1B (Zero-Label Signed `Autoseed-Anomaly`, 5 seeds):** Interior forbidden steric crater (`P(1,1)=1%` inside enriched `P=45%` flanks): global marginal rarity gets `AUROC = 0.673`; **multiplicative parallel-slope `SignedAutoseedAnomalyDetector` gets `AUROC = 1.000` (`TPR = 100%`, `FPR = 0.0%`)**.
- **Track 1C & 1D (Strictly Causal Online Prequential Epistatic Shift [5 seeds] + 200-Null Stationary FWER):**

| Method | Test $R^2$ | RMSE | NLL (b) | Cov90 | Rare RMSE | Cat Rate | Anchor Drift (Late) | Mech Rec (/2) | False Edits | **200-Null FWER** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Additive_Ridge` (ceiling) | 0.180 | 1.857 | 8.535 | 0.701 | 3.702 | 23.1% | 0.000 | 0.0 | 0.0 | — |
| `Static_Compressed` | 0.210 | 1.823 | 19.462 | 0.689 | 3.708 | 22.9% | 0.000 | 0.0 | 0.0 | 0.0% |
| `Static_E2E_MLP` | 0.200 | 1.834 | 20.391 | 0.661 | 3.726 | 22.9% | 0.131 | 0.0 | 0.0 | — |
| `Continuous_TTT` (online SGD) | 0.519 | 1.422 | 11.786 | 0.444 | 2.651 | 22.4% | 0.601 | 0.0 | 0.0 | 100%* (drift 0.123) |
| `Greedy_N1_ITSA` (no guard) | **-0.039** | 2.048 | 14.631 | 0.526 | 3.343 | 29.9% | 1.297 (1.310) | 0.2 | 5.8 | **100.0%** (200/200) |
| `ITSA_ExpandOnly` (no contract) | 0.857 | 0.769 | 3.090 | 0.805 | 1.328 | 5.2% | 0.342 (0.169) | 1.6 | 3.2 | — |
| **`ITSA_Full` (Bidirectional)** | **0.875** | **0.721** | **2.706** | **0.846** | **1.264** | **4.1%** | **0.259 (0.027)** | **1.6** | 2.0 | **0.0% (0/200)** |
| **`ITSA_With_SoftLib` (+distractor)** | **0.892** | **0.672** | **1.089** | **0.885** | **1.161** | **3.1%** | **0.240 (0.016)** | **1.8** | 1.0 | — |
| `Oracle` | 0.971 | 0.348 | 0.526 | 0.900 | 0.351 | 0.0% | 0.025 | 2.0 | 0.0 | — |

### Track 2 — Real Biological & Real Sequential Benchmarks (`results/track2_real_itsa.json`)

#### Track 2A-1: Real Human `GRB2-SH3` Double-Mutant Epistasis (`1,034` train singles → `62,189` unseen doubles, 3 orderings)
| Method | Causal $R^2$ | RMSE | NLL (b) | Rare/Epist RMSE | Cat Rate (>0.8σ) | Anchor Drift | Promoted Edits | Permuted Null FWER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Static_Additive` (singles only) | -0.008 | 1.035 | 11.701 | 1.714 | 59.4% | 0.000 | 0 | — |
| `Continuous_TTT` (online SGD) | 0.714 | 0.552 | 2.840 | 0.828 | 13.7% | 0.654 | 0 | — |
| `Greedy_N1_ITSA` (no guard) | 0.673 | 0.590 | 3.136 | 0.910 | 15.6% | 0.738 | 1,295.7 pairs | — |
| `ITSA_PairsOnly` (no global law) | 0.594 | 0.658 | 4.254 | 1.084 | 20.2% | 0.654 | 929.7 pairs | — |
| **`ITSA_Full` (Boltz + recond. pairs)** | **0.855** | **0.393** | **1.111** | **0.644** | **4.9%** | 0.577 | **1 law + 41.0 pairs** | **0.0% (0/50)** |

- **Honest biological audit (`2VWF.pdb` 3D contacts):** The 43 non-adjacent pairs discovered purely at inference time (zero PDB priors) had `11/43` (`25.6%`) direct `< 8 Å` 3D contacts vs `29.8%` background (`0.86×`, `p = 0.78`, **NOT enriched for direct 3D contacts**). Inspection reveals why: hubs at **pos 27** and **pos 49** dominate the discovered pairs (`(0,27), (1,27), (27,42..45), (2,49), (3,49), (18,49)`), reflecting **3-state folding-vs-binding gauge coupling** in bPCA rather than strictly pairwise 3D contacts (see [`OPEN_WALLS.md`](OPEN_WALLS.md)).

#### Track 2A-2: Real `Domainome 1.0` Unseen Human Protein Domains (`PF00046` & `PF00096`)
| Family (Unseen Domains) | `Static_SharedLibrary` | `Continuous_TTT` | `Greedy_N1_ITSA` | `ITSA_Full` (Sparse) | **`ITSA_Hybrid` (MDL-Gated)** | Within-Dom Null FWER |
|---|---:|---:|---:|---:|---:|---:|
| **`PF00046` Homeobox** (9 unseen, $L=56$) | $R^2=0.449$, 1.651b | $R^2=0.517$, 1.531b | $R^2=0.484$, 1.569b | $R^2=0.477$, 1.601b (drift 0.154) | **$R^2=0.514$, 1.536b** | **0.0%** |
| **`PF00096` Zinc Finger** (7 unseen, $L=22$) | $R^2=0.319$, 1.775b | $R^2=0.445$, 1.608b | $R^2=0.469$, 1.570b | $R^2=0.376$, 1.702b (drift 0.164) | **$R^2=0.449$, 1.604b** | **0.0%** |

- **Honest sparse-vs-dense boundary:** On unseen human paralogs where *almost every* residue position shifts slightly, pure sparse `ITSA_Full` is too conservative (trailing `Continuous_TTT` while maintaining lowest anchor drift and `0.0%` null FWER). Adding a 1-bit MDL-gated regime adapter (`ITSA_Hybrid`) matches `Continuous_TTT` on `PF00046` (`0.514` vs `0.517`) and beats it on `PF00096` (`0.449` vs `0.445`).

#### Track 2B: Real Public-Domain Mozart & Haydn Quartet Movements (125 Discovery → 124 Untouched Confirmation + 200 Stationary Nulls)
| Method | Real Conf NLL (bits/bar) | Late-Half NLL | Cat Surprise (>5b) | Real Movs Revised | **200-Null False Rev** | **200-Null NLL (↓)** |
|---|---:|---:|---:|---:|---:|---:|
| `Static_Stationary` | 2.776 | 2.731 | 6.7% | 0.0% | 0.0% | **2.696** |
| `Continuous_TTT` | **2.726** | **2.664** | **5.3%** | — | 100%* | 2.717 (+0.021b) |
| `Greedy_N1_ITSA` | 2.825 | 2.784 | 5.9% | 100.0% | **100.0%** | 2.804 (+0.108b) |
| `ITSA_Full` (sparse 1-state) | 2.775 | 2.730 | 6.7% | 8.1% | **0.0%** | **2.696** |
| **`ITSA_Hybrid` (1-bit G-gate)** | **2.756** | **2.696** | 6.4% | **49.2%** | **1.0% (2/200)** | **2.696 (+0.000b)** |

- **200-Null Stationary Check (Music):** `ITSA_Hybrid` fires on only `1.0%` (2/200) of stationary nulls with `+0.000b` null NLL degradation (vs `+0.022b` for `Continuous_TTT` and `+0.109b` for `Greedy_N1_ITSA`).

---

## 3. Direct Upgrade to `self-abstracting-networks` Router (`theory_upgraded_router.py` & `benchmark_router_ablation.py`)

Directly upgrading `adversarial_self_abstractor/proposer_router.py`'s legacy fixed per-sample cutoff (`min_mdl_gain_bits = 0.02`) and static frozen crystal output with **(1) the exact total-bit Telescoping Kraft Guard**, **(2) the 4-way total-bit noise-floor early-stopping controller**, and **(3) the Problem-2 Fluid-vs-Crystal MDL Switch** yields clean, verified gains across four head-to-head A/B tests ([`results/router_upgrade_ablation.json`](results/router_upgrade_ablation.json)):

![Head-to-Head SAN Router Upgrade Ablation](figures/router_upgrade_ablation.png)

| A/B Benchmark | `Legacy_ProposerRouter` (fixed `0.02b/s`) | `Dense_Ridge_Fluid` | `Theory_KraftOnly` | **`Theory_Upgraded` (Kraft + Fluid Sw.)** |
|---|---:|---:|---:|---:|
| **Test A — Small-$N$ Pure Null** (`60` runs, $N_{\text{va}}=60$) | `5.0%` FWER | — | **`0.0%` FWER** | **`0.0%` FWER** (`0/60`) |
| **Test B — Large-$N$ 1% Rare Pair** (`20` seeds, $N_{\text{va}}=3\text{k}$) | `5%` recall (`rareRMSE 1.56`, `6.0r`) | — | **`80%` recall** (`rareRMSE 0.45`) | **`80%` recall (`16×`, `rareRMSE 0.45`, `3.8r`)** |
| **Test C — Mixed-Phase (Sparse + 25 Polygenic)** (`5` seeds) | $R^2=0.743$, `cat 14.7%` | $R^2=0.858$, `rareRMSE 2.08` | $R^2=0.743$, `cat 14.7%` | **$R^2=0.937$, `rareRMSE 0.49`, `cat 0.3%`** (`fl=100%`) |
| **Test C Control — Sparse-Only (0 Polygenic)** (`5` seeds) | $R^2=0.924$ (`2.0c`, `fl=0%`) | $R^2=0.829$, `rareRMSE 2.18` | $R^2=0.924$ (`2.0c`) | **$R^2=0.924$ (`2.0c`, `fl=0%` zero false unlock!)** |
| **Test D — Real `Domainome PF00096`** (`7` unseen human doms) | $R^2=0.209$, `1.868b`, `12r` | — | $R^2=0.224$, `1.855b`, `6r` | **$R^2=0.344$ (`+0.135`), `1.729b`, `6r` (`2×` faster)** |

---

## 4. Reproduce Everything

```bash
# 1. Verify all 24 Lean 4.37.1 theorems (0 sorry, 0 warnings)
/home/agy/.local/lean-4.37.1-linux/bin/lean inference_self_abstraction/proofs/InferenceSelfAbstraction.lean

# 2. Run unit tests (4/4 passing)
PYTHONPATH=. python3 inference_self_abstraction/test_itsa.py

# 3. Run Track 1 (Synthetic CEGAR, Autoseed-Anomaly, Prequential Epistatic Shift, 200-Null FWER)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=. python3 inference_self_abstraction/benchmark_synthetic_itsa.py

# 4. Run Track 2 (Real GRB2-SH3, Domainome PF00046/PF00096, Mozart/Haydn Quartets)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=. python3 inference_self_abstraction/benchmark_real_itsa.py

# 5. Regenerate 300-DPI figure
python3 inference_self_abstraction/make_figures.py
```
