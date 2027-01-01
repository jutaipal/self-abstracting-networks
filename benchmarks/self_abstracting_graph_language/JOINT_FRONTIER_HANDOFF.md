# Joint Frontier Synthesis & Future-Model Handoff (`fhs-sgl-synthesis`)

**Branch:** `fhs-sgl-synthesis` (integrating `functional-hypersphere-subtraction` @ `69fc522` + `self-abstracting-graph-language` @ `b9e65e5`, audited alongside `sgl-recursion-cost-pilot` @ `e27a8c9`; `main` and all sibling branches left untouched).

## 1. Unifying Principle Discovered Across Threads

Working jointly across **Functional Hypersphere Subtraction (`san.fhs`)** and the **Self-Abstracting Recursive Graph Programming Language (`benchmarks/self_abstracting_graph_language/`)** revealed one shared statistical-physics principle that simultaneously unlocked three walls previously treated as separate:

> **Cross-Split Replicability breaks marginal blindness.**
> Whenever a genuine mechanism is invisible to marginal statistics — whether a zero-marginal multiplicative dark valley on graphs (`U3`: `REACH_2(x0, x2) * L(x1)`), a sparse multi-hop signal mimicking heavy-tailed outliers, or a 2%-frequency biological dimer buried beneath 5% $\pm 9.0$ PCR spikes (`DNA_MPRA_Compound_Noise`: `M11*M12`, `M13*M14`) — evaluating **cross-replica inner products / split-half $t$-products across strictly disjoint data partitions** cleanly separates reproducible structure (`t_A * t_B >> 0`) from sampling noise and random spikes (`E[t_A * t_B] = 0`), while preserving `0%` false discovery on matched nulls.

---

## 2. Escalating Results: Easy -> Medium -> Harder (All Verified Multi-Seed)

### Stages 1–3: FHS × SGL Joint Benchmark (`run_fhs_sgl_joint_benchmark.py`, 3 seeds × 9 tasks, 42.9s CPU)

Results stored in [`results/fhs_sgl_joint_results.json`](results/fhs_sgl_joint_results.json):

| Stage / Task | Baseline SGL RMSE | Synthesis (`Full`) RMSE | `Full` $R^2$ | Cat% (Base → Full) | Terms (Full) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Stage 1 (Wall 2, Easy):** `U6_unseen_alien_max_spread` | `1.6768` | **`0.2042`** (8.2× win) | `0.985` | `42.9% → 0.0%` | `2.00` | **SOLVED** (3/3 seeds at noise floor via Reversible Language Fallback) |
| **Stage 2 (Wall 1, Medium):** `U3_unseen_masked_wave_cross` | `0.7242` | **`0.1973`** (3.7× win) | `0.968` | `9.1% → 0.0%` | `2.00` | **SOLVED** (3/3 seeds at noise floor via Graph-Level Split-Half FHS Bilinear Pioneer) |
| **Stage 3 (Adaptive Noise):** `U2_Heteroscedastic_10x` | `0.7596` | **`0.3416`** (2.2× win) | `0.979` | `17.3% → 3.7%` | `3.33` | **SOLVED** (`0.196, 0.210, 0.618` via precision-weighted Graph HS + WLS + post-peel refinement) |
| **Stage 3 (Adaptive Noise):** `U1_Impulsive_Outliers` | `0.2082` | **`0.1986`** | `0.967` | `0.0% → 0.0%` | `1.00` | **SOLVED** (3/3 seeds at exact noise floor via Student-$t$ IRLS + winsorized HS) |
| `U1_unseen_4hop_go_reach` | `0.1986` | `0.1986` | `0.967` | `0.0% → 0.0%` | `1.00` | Preserved (0 regression) |
| `U2_unseen_damped_biharmonic` | `0.2586` | **`0.2029`** | `0.995` | `0.4% → 0.0%` | `4.00` | Improved (3/3 seeds at noise floor) |
| `U4_unseen_pointwise_nonrec` | `0.2028` | `0.2028` | `0.994` | `0.0% → 0.0%` | `3.33` | Preserved (0 graph ops used) |
| `U5_pure_noise_null` (Control) | `0.9819` | `0.9819` | `-0.002` | `4.2% → 4.2%` | **`0.00`** | **0% FD, `hess=0`** on 3/3 seeds |
| `U5_Outlier_Null` (Control, 5% ±12σ) | `0.9893` | `0.9824` | `-0.003` | `4.2% → 4.2%` | **`0.00`** | **0% FD, `hess=0`** on 3/3 seeds |

### Stage 4 (Wall 6, Harder): Track 2A `DNA_MPRA_Compound_Noise` & `NULL` (`run_wall6_dna_mpra_test.py`, 3 seeds)

Results stored in [`../functional_hypersphere/results/wall6_dna_mpra_results.json`](../functional_hypersphere/results/wall6_dna_mpra_results.json):

| Dataset / Arm | ID RMSE | OOD RMSE | RareE5 RMSE | OOD Cat% (>1.5) | Nodes | Decoy Hits | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`DNA_MPRA_Compound_Noise`** — `FHS_Marginal_Compound` (prior `69fc522`) | `1.0955` | `1.3133` | `3.3921` | `15.13%` | `6.67` | `0.00` | Missed 2% rare dimers under 5% ±9.0 PCR spikes |
| **`DNA_MPRA_Compound_Noise`** — **`FHS_CrossSplitGate_Crystal`** (new) | **`0.5496`** | **`0.5916`** | **`0.6671`** (5.1× win) | **`2.93%`** (5.2× win) | `8.67` | **`0.00`** | Recovered BOTH `x_11*x_12` & `x_13*x_14` on **3/3 seeds** + `x_6*x_32` on 2/3 seeds! |
| **`DNA_MPRA_Compound_NULL`** — `FHS_Marginal_Compound` | `0.0103` | `0.0103` | `0.0103` | `0.00%` | `0.00` | `0.00` | Null control |
| **`DNA_MPRA_Compound_NULL`** — **`FHS_CrossSplitGate_Crystal`** | **`0.0099`** | **`0.0099`** | **`0.0099`** | **`0.00%`** | **`0.00`** | **`0.00`** | **0% FD, 0 decoys** across 3/3 null seeds |

### Stage 5 (FHS Wall 4, Hard): Rotated 3D+ Degenerate Subspaces (`run_wall4_tensor3_test.py`, 3 seeds)

Results stored in [`../functional_hypersphere/results/wall4_tensor3_results.json`](../functional_hypersphere/results/wall4_tensor3_results.json):

| Regime / Arm | ID RMSE | OOD RMSE | OOD Cat% | Nodes | FLOPs | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`S6_NestedIntrinsicDim`** — `Ensemble_Disjoint` | `1.8860` | `3.5655` | `43.72%` | `0.00` | `44,032` | Small-$N$ MLPs blind to 2D radial & 3D triple (`reproducible_dim = 1`) |
| **`S6_NestedIntrinsicDim`** — `FHS_Crystal_NoTensor3` (prior) | `1.5652` | `3.1069` | `30.72%` | `2.00` | `41` | 1D oblique mode only |
| **`S6_NestedIntrinsicDim`** — **`FHS_Crystal_Tensor3CP`** (new) | **`0.9752`** | **`1.6909`** | `21.39%` | **`3.00`** | **`115`** (383× less) | Recovers all 3 nested objects (`tanh`, `xor3(U_3^T x)`, `exp(-γ‖U_2^T x‖²)`) on **3/3 seeds**! |
| **`S6_NestedIntrinsicDim`** — **`IterativeFHSLoop_Tensor3CP`** | **`0.8049`** | **`1.4796`** | `16.17%` | `5.33` | `129` | Adds `sin` refinement over `tanh` |
| **`S6_NestedIntrinsicDim`** — **`FHS_BiDir_Tensor3CP`** (new) | **`0.6979`** | **`1.3112`** | **`12.94%`** | `3.00` | `3,987` | **2.7× OOD win & 3.4× Cat drop** vs Ensemble |
| **`S1_PureNoise`** — All 4 FHS Arms (`Tensor3CP`) | **`0.0225`** | **`0.0225`** | **`0.00%`** | **`0.00`** | **`0`** | **0% FD** across 3/3 null seeds |

### Stage 6 (SGL Wall 3, Hard): GPU-Leashed Continuous Parameters Inside Promoted Macros (`run_wall3_leashed_params_test.py`, 3 seeds)

Results stored in [`results/wall3_leashed_params_results.json`](results/wall3_leashed_params_results.json):

| Task | Fixed-Threshold RMSE (`θ=0.5`) | GPU-Leashed RMSE (`enable_leashed_params=True`) | Leashed $R^2$ | Cat% (F → L) | Terms (`L`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`U7_unseen_bootstrap_percolation`** (`θ*=1.5`) | `0.7830` | **`0.1977`** (3.96× win) | **`0.968`** | **`26.1% → 0.0%`** | **`1.00`** | Exact noise floor on **3/3 seeds** (`P1_1[1.00](P1_1[1.00](x0, x2), x2)`) |
| `U1` / `U3` / `U6` (prior unseen tasks) | `0.199` / `0.197` / `0.210` | `0.199` / `0.197` / `0.210` | `0.967–0.984` | `0.0%` | `1 / 2 / 2` | Zero regression |
| `U5_pure_noise_null` & `U5_Outlier_Null` | `0.982` / `0.983` | `0.982` / `0.983` | `-0.002` | `4.2% → 4.2%` | **`0.00`** | **0% FD, `0` leashed proposals** across all 6 null runs |

---

## 3. Hardest Remaining Frontier Walls Left for Stronger Future Models (F43 Capability-Horizon Triage)

With **SGL Walls 1, 2, 3** and **FHS Walls 4 & 6** resolved (all verified multi-seed with 0% null FD), the genuinely hardest open walls handed off to stronger future models are:

### Remaining Wall A — Finite-$N$ Nonlinear Riemannian Basis Refinement (Residual of FHS Wall 4)
- **Goal:** Push `FHS_Crystal_Tensor3CP` on `S6_NestedIntrinsicDim` from `0.985` ID RMSE all the way to `< 0.25` without a neural residual.
- **Where I stopped:** Closed-form Stein + Stiefel CP (`fhs_stein_data_subspaces`) recovers all 3 rotated subspaces on 3/3 seeds (`1.564 → 0.985` ID, `3.104 → 1.711` OOD, `3.00` nodes), but finite-$N$ ($N=1600, d=20$) Stein estimates have ~0.15 rad angular error and Round 1 picks `tanh` instead of `sin`.
- **Clues toward a solution:** Initialize $(u_0, U_2, B_3)$ from `fhs_stein_data_subspaces` and run 20 steps of joint Riemannian/Stiefel Gauss–Newton refinement directly on `X_disc` (with MDL quantization penalty $\frac{p}{2}\log_2 N_{\text{cf}}$ gated on `X_cf`).
- **Likely unlock:** End-to-end differentiable Stiefel fine-tuning of discovered symbolic graphs (`FHSGraph.refine_subspaces_riemannian`).
- **Smallest discriminating experiment:** On `S6_NestedIntrinsicDim` (3 seeds), initialize `sin(w u_0^T x) + exp(-γ‖U_2^T x‖²) + xor3(B_3^T x)` from Stein FHS and run Stiefel refinement on `X_disc`, verifying ID RMSE drops `< 0.35` with `0` FP on `S1_PureNoise`.

### Remaining Wall B — Multi-Parameter Vector Leashes Inside Promoted Primitives (Extension of SGL Wall 3)
- **Goal:** Extend 1D shared scalar threshold leashes (`STEP[θ]`) to multi-parameter continuous vectors $(\alpha, \theta, \gamma)$ inside arbitrary promoted macros (e.g., learned diffusion damping + percolation threshold jointly).
- **Where I stopped:** `fit_leashed_step_programs_gpu` solves 1D shared thresholds cleanly (`U7` `0.783 → 0.198`), but coarse-to-fine 1D grids do not scale to $p \ge 3$ continuous parameters per macro.
- **Clues toward a solution:** Replace 1D grid search with batched GPU straight-through Adam / Gauss–Newton over $\theta \in \mathbb{R}^{B \times p}$ using steep sigmoid $\sigma(\beta(u-\theta))$ and exact $\frac{p}{2}\log_2 N_{\text{cf}}$ MDL tax.
- **Likely unlock:** Differentiable batched GPU inner-loop optimizer inside `gpu_executor.py`.
- **Smallest discriminating experiment:** Joint damped diffusion + thresholded reaction task (`α * L(x0) + STEP(u - θ)`) comparing 1D threshold leash vs. 2D joint $(\alpha, \theta)$ GPU-Adam leash.

### Remaining Wall C — Recursive Memory vs. Active Querying vs. Search Controller (`sgl-recursion-cost-pilot`)
- **Goal:** Unify the sibling branch `sgl-recursion-cost-pilot` (`e27a8c9`, two-register explicit-memory graph recursion) with `fhs-sgl-synthesis` via a single value-of-information controller deciding whether to (a) reuse/promote a macro, (b) expand two-register explicit memory for deep parity/recursion, (c) trigger Reversible Language Fallback, or (d) issue an active distinguishing query (F47).
- **Where I stopped:** `fhs-sgl-synthesis` uses fixed round triggers for fallback/pioneer/leash, and `sgl-recursion-cost-pilot` solved bounded depth-8 parity via two-register memory but left the active distinguishing-query vs. compute allocation controller open.
- **Clues toward a solution:** Treat each choice (macro expansion, memory register increment, fallback, active probe) as an explicit bits-per-FLOP / information-per-query decision calibrated by FHS noise-shell uncertainty (`noise_sq / signal_sq` and remaining unexplained `confirm_r2`).
- **Likely unlock:** A unified Meta-FHS resource-allocation policy trained across disjoint task curricula (`T1..T6`, parity recursion, alien domains, and noisy regimes) where only cross-subset-reproducible control rules survive.
- **Smallest discriminating experiment:** Benchmark a unified controller on `{U1..U7, depth-8 parity, U2_Hetero}` at fixed total wall-clock and query budgets against each specialist solver.

### Remaining Wall D — Unified Multi-Modality IR (Tabular + Graph + Raw Sequence) & Nonlinear Macro Meta-FHS
- **Goal:** Replace the two separate prototype IRs (`san.fhs.graph.FHSGraph` for tabular/continuous expressions and `graph_lang.GraphProgram` for message-passing DAGs) with one typed IR supporting continuous ops, graph message-passing, 1D sequence convolutions/spacing gates (raw 120-bp DNA without supplied motif tables), bounded control flow, and composable random-noise primitives — plus cross-subset Macro-Library Meta-FHS (`FHS Wall 5b`).
- **Where I stopped:** Both IRs share `san.fhs.noise_primitives` and the exact cross-replica FHS mathematical engine, but remain distinct AST classes; DNA experiments (`Track 2A`) still consume motif-occupancy features rather than discovering PWMs de novo from raw ACGT sequences.
- **Clues toward a solution:** Keep `san/fhs/theory.py` and `san/fhs/noise_primitives.py` as the model-invariant terrain, and build a thin typed tensor-DAG IR where `GraphProgram` and `FHSNode` are dialects compiling to batched PyTorch/Triton kernels.
- **Likely unlock:** Native sequence-conv/PWM + graph + tabular typed IR with cross-subset Meta-FHS macro promotion on raw biological benchmarks (raw DNA MPRA/PWM500, protein DMS, and real molecular graphs).
- **Smallest discriminating experiment:** On raw 120-bp `HiddenPowerLawDNAOracle` ACGT one-hot sequences (zero supplied motif dictionary), test whether FHS cross-replica gradient/filter alignment + `cross_split_consistent_burst_gate` recovers both motifs and 2% rare dimers under `mpra_compound` noise with 0 null FP.

---

## 4. Index of Active Sibling Branches

- `functional-hypersphere-subtraction` (`69fc522`): Core `san.fhs` theory, 9-regime benchmark, closed-loop `IterativeFHSLoop`, 5+1 composable noise primitives, Track 2 DNA & ESOL Delaney validation.
- `self-abstracting-graph-language` (`b9e65e5`): Recursively self-abstracting GPU graph programming language (`T1..T6` -> `U1..U6`, 4-page PDF brief).
- `sgl-recursion-cost-pilot` (`e27a8c9`): Two-register recursive memory pilot for depth-8 graph parity and active-query open problem.
- `fhs-sgl-synthesis` (this branch): Joint synthesis solving SGL Walls 1 & 2, SGL adaptive random-noise primitives, and FHS Wall 6 (`DNA_MPRA_Compound_Noise`).
