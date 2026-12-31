# Adaptive Recursive Self-Abstracting Graph Language (`adaptive-recursive-sgl`)

Empirical reconciliation of independent SGL pilot `e27a8c94` (`origin/sgl-recursion-cost-pilot`) and GPU SGL pilot `b9e65e5f` (`origin/self-abstracting-graph-language`), incorporating Astra's falsification guidelines (opaque IDs, matched all-in cost accounting, stop protection on noise, reversible Level-0 fallback, and explicit supplied-vs-discovered auditing).

## Three Empirical Tracks

1. **Track 1 — Discriminating Hypersphere Subtraction Audit ([`hypersphere_study.py`](hypersphere_study.py)):**
   - Diagnoses why `b9e65e5f` had 30/30 identical paired RMSEs (pre-filter only before `val_confirm` Kraft-MDL + unshrunk Ridge predictions).
   - Evaluates 4 strictly blind arms across 6 regimes (`H1`–`H6`, 5 deterministic seeds on RTX 3060 GPU):
     - **H1 Low-SNR Predictive:** Radial shrinkage lowers RMSE `1.6112 → 1.5493` (`-3.8%`).
     - **H2 Scarce Confirm (`B=2048, N_cf=12`):** GPU pre-stripping cuts FD `20% → 0%` and ridge fits `64.0 → 2.2`.
     - **H3 GPU Compute Efficiency (`B=4096`):** Cuts downstream ridge fits `171×` (`512 → 3.0`) and wall-clock time `3.74×` (`87.0 → 23.3 ms`).
     - **H4 Rare 2.5% Localized Motif (Counterexample 1):** Global isotropic HS drops recall `0.80 → 0.40` (pocket RMSE `1.299 → 1.484`); Adaptive split-half support HS partially recovers `0.60` (`1.411` pocket RMSE, `0%` FD across 20 sparse decoys).
     - **H5 Structured Graph Noise `2.5 A²z` (Counterexample 2):** No HS `100%` FD, Global isotropic HS `40%` FD (`8.6` false survivors); Adaptive Graph-Swap Null Shadow achieves **`0%` FD** (`18.4 ms`, RMSE `2.477`).
     - **H6 Weak Complementary Partner:** Global isotropic HS drops weak partner (`0.50` recall, RMSE degrades `0.464 → 0.525`); Adaptive Residual Peeling achieves **`1.00` recall** (`0.450` RMSE).

2. **Track 2 — Learnable Language-Writing Rules ([`meta_language.py`](meta_language.py)):**
   - Removes the hardcoded `P(P(u,v),v)` free lunch by placing 7 explicit AST meta-rules (`R0`–`R6`, including decoy bloat `R6_BLOAT_DEC_WRAP`) inside a cross-validated rule learner.
   - **Compositional Curriculum (5/5 seeds):** Discovers shorter 2-op idempotent dilation `P1(x0, x1) = MASK(x0, NBR_MAX(x1))`, enables `R1_EXTRACT_PAIR + R3_SELF_COMPOSE_2` (`100%`), promotes Level-2 4-hop `P2` (`max_level = 2.0`), and rejects decoy `R6` (`0%`).
   - **Shallow Counterexample Curriculum (5/5 seeds):** Learns to turn recursive composition completely **OFF** (`R0_ATOM_ONLY = 100%`, `max_level = 0.0`).

3. **Track 3 — Frozen Five-Action Meta-Controller & All-In Cost Accounting ([`adaptive_director.py`](adaptive_director.py), [`run_adaptive_benchmark.py`](run_adaptive_benchmark.py)):**
   - Mixes 8 unfamiliar shifted tasks (`M1`–`M8`) under strictly opaque IDs (`task_00`..`task_07`) across 5 unseen test seeds (`40` tasks per arm), charging EVERY setup, counterfactual training, search, query, 2-register memory sweep, and neural epoch into `AllInCostLedger`.
   - **`HASA_Adaptive_Director` (frozen):** **`92.5%` solve rate** (matching `Oracle_Best_Action` `92.5%` vs. `50.0%` Level-0 1× / 4× Enum and `62.5%` best fixed single remedy), **`0.0%` null FD**, **`2.5%` catastrophic rate**, **`0.230` NRMSE**.
   - **All-In Cost & `e27a8c94` Reconciliation:** Under tight shared ceilings (`≤ 1.5M`), `F_setup = 2,034,698` (`F_lang = 556,528` + `F_dir = 1,478,170`) exceeds the ceiling (`0` solved, directly reproducing `e27a8c94`!). Past break-even horizons **`H* = 19.2`** (vs. `Level0_4x`) and **`H* = 25.8`** (vs. `Recursive_L2_Always`), and at `B = 3.0M` shared ceiling, `HASA_Adaptive_Director` overtakes both fixed enumeration and always-recursive L2 while preserving the `M4` alien-max wall (`40%` solved) honestly.

## Files & Replay

- Report: [`Adaptive_Recursive_SGL_Report.pdf`](Adaptive_Recursive_SGL_Report.pdf)
- Raw results: [`results/hypersphere_study.json`](results/hypersphere_study.json), [`results/adaptive_benchmark.json`](results/adaptive_benchmark.json), [`results/LEADERBOARD.tsv`](results/LEADERBOARD.tsv)
- Open walls: [`OPEN_WALLS.md`](OPEN_WALLS.md) | Mission & verbatim prompt: [`MISSION.md`](MISSION.md)
- Tests: `pytest -v benchmarks/adaptive_recursive_sgl/test_adaptive_recursive_sgl.py` (6/6 green; 9/9 green with prior SGL tests)
- Full replay: `bash replay.sh`
