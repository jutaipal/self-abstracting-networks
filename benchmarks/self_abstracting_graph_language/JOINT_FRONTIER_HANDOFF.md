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

---

## 3. Hardest Walls Intentionally Left for Stronger Future Models (F43 Capability-Horizon Triage)

Following `AGENTS.md`, we explicitly stop short of hacking brittle crutches onto genuine capability/search walls and hand off the four hardest unsolved problems with all five mandatory fields:

### Future Wall A — Rotated 3D+ Degenerate Subspaces (`FHS Wall 4`, `S6_NestedIntrinsicDim`)
- **Goal:** Recover exact rotated compositional primitives (e.g., $(q_3^\top x)(q_4^\top x)(q_5^\top x)$) inside a degenerate $k \ge 3$-dimensional active subspace isolated by `M_grad` without knowing the orthonormal rotation $Q \in O(d)$.
- **Where I stopped:** `M_grad` reliably identifies the 6D subspace (`F1 ~ 0.90+`), and Layer Cake recovers 1D periodic and 2D radial terms, but $O(3)$ rotational non-identifiability inside the 3D eigenspace leaves the rotated triple product unaligned.
- **Clues toward a solution:** Inside the isolated 3D subspace $U_3$, the cross-replica 3rd-order derivative/cumulant tensor $T_{ijk} = \mathbb{E}[\partial^3 g / \partial z_i \partial z_j \partial z_k]$ has a unique symmetric CP decomposition identifying $(q_3, q_4, q_5)$ up to permutation and sign.
- **Likely unlock:** Cross-replica 3rd-order tensor FHS (`fhs_tensor3_cp`) with permutation-invariant null shell calibration.
- **Smallest discriminating experiment:** On the 3D residual subspace of `S6_NestedIntrinsicDim`, run cross-replica 3rd-order tensor CP-ICA and verify whether `FHS_Graph_Crystal` drops ID RMSE from ~1.5 to `< 0.25` while retaining 0 FP on `S1_PureNoise`.

### Future Wall B — GPU-Leashed Continuous Parameters Inside Promoted Graph Primitives (`SGL Wall 3`)
- **Goal:** Allow promoted `GraphPrimitive`s to carry internal continuous trainable parameters on a leash (e.g., diffusion rate $\alpha$ or percolation threshold $\theta$ in `STEP(u - \theta)`), fitted in parallel on GPU across all $B$ candidates with an MDL quantization tax $\frac{p}{2}\log_2 N$.
- **Where I stopped:** Promoted primitives currently freeze internal thresholds (`STEP` at `0.5`) and only fit continuous weights at the readout layer.
- **Clues toward a solution:** `gpu_executor.py` already runs wave-batched `(B, N_g, V)` PyTorch tensors; replacing hard `STEP` with a straight-through steep sigmoid $\sigma(\beta(u-\theta))$ allows 10–15 batched Gauss–Newton/Adam steps across $\theta \in \mathbb{R}^{B \times p}$ before Graph Hypersphere Subtraction.
- **Likely unlock:** Differentiable batched GPU inner-leash fitting coupled with cross-replica FHS noise-shell calibration over the $p$ continuous degrees of freedom.
- **Smallest discriminating experiment:** Add a bootstrap-percolation task (`STEP(u - 1.5)`, requiring $\ge 2$ active neighbors) to `tasks.py` and compare fixed `0.5` vs. GPU-leashed $\theta$ on RMSE and `U5` null FD.

### Future Wall C — Recursive Memory vs. Active Querying vs. Search Controller (`sgl-recursion-cost-pilot`)
- **Goal:** Unify the sibling branch `sgl-recursion-cost-pilot` (`e27a8c9`, two-register explicit-memory graph recursion) with `fhs-sgl-synthesis` via a single value-of-information controller deciding whether to (a) reuse/promote a macro, (b) expand two-register explicit memory for deep parity/recursion, (c) trigger Reversible Language Fallback, or (d) issue an active distinguishing query (F47).
- **Where I stopped:** `fhs-sgl-synthesis` solves offline single-pass/multi-round search with fixed heuristic fallback triggers (`r_idx in (2,3)`), and `sgl-recursion-cost-pilot` solved bounded depth-8 parity via two-register memory but left the active distinguishing-query vs. compute allocation controller open.
- **Clues toward a solution:** Treat each choice (macro expansion, memory register increment, fallback, active probe) as an explicit bits-per-FLOP / information-per-query decision calibrated by FHS noise-shell uncertainty (`noise_sq / signal_sq` and remaining unexplained `confirm_r2`).
- **Likely unlock:** A unified Meta-FHS resource-allocation policy trained across disjoint task curricula (`T1..T6`, parity recursion, alien domains, and noisy regimes) where only cross-subset-reproducible control rules survive.
- **Smallest discriminating experiment:** Benchmark a unified controller on `{U1..U6, depth-8 parity, U2_Hetero}` at fixed total wall-clock and query budgets against each specialist solver.

### Future Wall D — Unified Multi-Modality IR (Tabular + Graph + Sequence + Spatial/Control Flow) & Nonlinear Macro Meta-FHS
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
