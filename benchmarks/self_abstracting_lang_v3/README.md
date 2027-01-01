# Self-Abstracting Graph Language V3 (`self-abstracting-lang-v3`)

End-to-end lifelong self-abstracting graph programming language resolving all four open walls (`A`–`D`) from `self-abstracting-lang-v2@5ae6aad3` on an NVIDIA RTX 3060 GPU.

## Verified Results (5 Seeds, RTX 3060 GPU)

1. **Experiment 1 — Cracking Wall C (3-Mode `FIXPOINT`) & Wall A (Nonlinear-Moment Beam) Across 10 Unseen Shifted Tasks ([`lang_v3.py`](lang_v3.py), [`run_lang_v3_benchmark.py`](run_lang_v3_benchmark.py)):**
   - **Solvable-9 Solve Rate:** `Flat_Level0_Greedy` `15.6%` (NRMSE `0.689`) → `LangV2_Baseline` `60.0%` (NRMSE `0.362`) → **`LangV3_Full` `93.3%` (NRMSE `0.093`, `0.0%` null FD)**!
   - **Wall C (3-Mode Unbounded `FIXPOINT`):**
     - `L1` `11×11` unbounded Go reach (`monotone_bool`): **`100%` (`0.000` NRMSE)**
     - `L3` `30`-node Bellman–Ford shortest-path distance (`min_plus_relax`, shifted from `14`-node): **`100%` (`0.000` NRMSE)** vs. `0%` LangV2
     - `L4` `36`-node screened-Poisson equilibrium (`damped_linear`, shifted from `16`-node): **`100%` (`0.070` NRMSE)** vs. `0%` LangV2
   - **Wall A (Nonlinear-Moment `|f_c|/f_c^2` GPU Beam):**
     - `L7` symmetric `|NBR_MAX^2(x0) - NBR_MAX(x1)|`: **`0%` (V2) → `80%` (`0.249` NRMSE)**
     - `L8` Dirichlet quadratic energy `(x0 - NBR_MEAN(x0))^2`: **`0%` (V2) → `100%` (`0.037` NRMSE)**
   - **Honest Controls:** `L9` structured graph-smooth noise **`0.0%` FD**; `L10` global chaotic 3-way product control **`0%`** (honestly unreachable).

2. **Experiment 2 — Cracking Walls B & D (`F_setup = 0` Lifelong Online Language + LinUCB Bandit, [`online_lang_director.py`](online_lang_director.py)):**
   - **Zero upfront setup (`F_lang = 0, F_dir = 0`):** Online solve rate climbs across five opaque rounds from **`75.0% → 83.3% → 79.2% → 87.5% → 91.7%`** (mean `83.3%`; Run 0 `87.5%`, cold `M4` lifted `40% → 80%`, `0.0%` FD on Run 0, `13.3%` exploratory FD across 3 stream orders with `0` noise promotions).
   - **Abrupt Non-Stationary Regime Shift:** Phase 1 (Continuous/Hybrid/Null) `68.8%` (`0.0%` FD) → Phase 2 (Abrupt Discrete Shift) **`87.5%`**.
   - **Dominates Every Equal Shared Ceiling (`150k`–`3.0M`):** `4.67` at `150k`, `12.67` at `300k`, **`22.33` at `537.6k` (`e27a8c94` ceiling — `2.1×` LangV2, `6×` L0-4×, vs. `0.0` in `77a4da4a`)**, **`64.42` at `1.5M`**, **`128.84` at `3.0M`**.

## Deliverables & Replay

- 4-page PDF brief: [`Self_Abstracting_Lang_V3_Report.pdf`](Self_Abstracting_Lang_V3_Report.pdf)
- Results: [`results/lang_v3_benchmark.json`](results/lang_v3_benchmark.json), [`results/LEADERBOARD.tsv`](results/LEADERBOARD.tsv)
- Tests: `17/17` green across `test_lang_v3.py`, `test_lang_v2.py`, `test_adaptive_recursive_sgl.py`, `test_self_abstracting_graph_language.py`
- Replay: `bash replay.sh`
