# Reasoning-Error-Blocked Discovery Suite (`F46`, `F43`, `F06`, `F34`, `F44`, `F45`, `F47`)

Branch: `hypersphere-math-graph`

## Overview
Directly grounded in `san/advisers/reasoning_helper.py` (`F03–F47`), this suite targets discoveries that are **NOT blocked by Turing/Gödel** and **NOT blocked by missing data (Information Walls)**, but are **severely blocked by reasoning errors (`F43`)** when naive pipelines, post-transform heuristics, or black-box ML are used:

1. **Challenge 1 — `F46` Raw-Space Background Hypersphere Subtraction Before Nonlinear Transforms (`d = 32..512`):**
   - Pure nonlinear pairwise energy $y_{uv} = 3.5 \exp(-\|S_u - S_v\|^2 / \tau)$ on rank-3 latent states hidden inside an isotropic high-$d$ background hypersphere ($2 d \sigma^2 = 64.0$ at $d = 512$).
   - At `d = 512`: `Naive_NonlinearFirst` collapses to **`R^2 = -0.002`**, `PostTransformDebias` collapses to **`0.066`**, `MLP_Raw` degrades to **`0.259`**, while **`HASA_F46_RawShellSub` holds `R^2 = 0.887`**, **`Graph AUROC = 0.996`**, and **`0/25` total null false positives** (`0/5` at every $d$).
2. **Challenge 2 — `F06 + F34 + F45` Formal Fog (Hidden Rare-Regime Zero-Marginal Interaction):**
   - 90% bulk obeys linear/graph Mechanism A ($R^2 \approx 0.90$); 10% rare pocket obeys zero-marginal $3.6 x_1 x_2$.
   - `GlobalA` (`F45` blind), `OFAT_Marginal` (`F34` blind), and `GlobalInteraction` (`F06` blind) all fail (`Rare RMSE = 3.24–3.66`, `q99 = 4.83`).
   - **`HASA_F06_F34_F45_Full`** recovers exact Mechanism C in **`100%` of seeds (`0/5` null false triggers)**, cutting Rare RMSE **`9.2×` (`3.661 → 0.398`)** and **q99 tail error `70×` (`4.827 → 0.069`)**.
3. **Challenge 3 — `F44` Heavy-Tail Auto-Hardening + `F47` 50/50 Query Bandwidth:**
   - **F44 (`Student-t df=1.35` + 2% spikes):** Naive Gaussian OLS suffers **`37.8%`** diffusivity error; **`HASA_F44_AutoHarden`** (raw temporal median despiking + MAD-damped Huber-IRLS) drops error **`12.0×` to `3.14%`** (`cons < 1e-15`) while staying **`0%` silent on clean Gaussian data**.
   - **F47 (Sparse ~6% narrow ring):** Uniform random queries get **`0.317` bits/query** (`IoU@80 = 0.842`); **`HASA_F47_50_50_Boundary`** achieves **`0.976` bits/query** (`3.1×` Shannon bandwidth) and **`IoU@20 = 0.922`** (beating `Uniform@80` with `4×` fewer queries; `IoU@80 = 0.951`).

## Key Artifacts
- **Lean 4.16.0 Proofs (8 theorems, `0 sorry`):** [proofs/ReasoningObstructions.lean](proofs/ReasoningObstructions.lean), [proofs/verification.txt](proofs/verification.txt)
- **4-Page Visually Verified Report:** [Reasoning_Blocked_Discovery_Report.pdf](Reasoning_Blocked_Discovery_Report.pdf)
- **Honest Self-Audit & Open Walls:** [OPEN_WALLS.md](OPEN_WALLS.md)
- **Raw Results & Leaderboard:** [results/reasoning_blocked_results.json](results/reasoning_blocked_results.json), [LEADERBOARD.tsv](LEADERBOARD.tsv)
- **Unit & Regression Tests (`19/19` passing):** [test_reasoning_blocked.py](test_reasoning_blocked.py)
- **Replay:** `bash benchmarks/reasoning_blocked_discovery/replay.sh`
