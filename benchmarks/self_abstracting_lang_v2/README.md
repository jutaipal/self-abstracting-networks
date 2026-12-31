# Self-Abstracting Graph Language V2 (`self-abstracting-lang-v2`)

Follow-on language-building branch from `adaptive-recursive-sgl@77a4da4a`. Unifies DAG macros, first-class unbounded `FIXPOINT` loops, and primitive-accelerated `TWOREG_LOOP` register machines inside a reversible, context-scoped `DialectLibrary`, while directly attacking Walls 1 and 2 from `77a4da4a`.

## Core Capabilities & Verified Results (RTX 3060 GPU, 5 Seeds)

1. **Unified Multi-Domain Language Discovery ([`lang_v2.py`](lang_v2.py), [`language_builder.py`](language_builder.py)):**
   - **Discrete Reachability & Memory:** Discovers `P1_1 = MASK(x0, NBR_MAX(x1))`, wraps it in first-class **`FP2_4 = FIXPOINT(P1_1, state=arg1)`** (generalizing from `5×5` to unseen **`11×11`** arbitrary-diameter grids at **`100%` solve / `0.000` NRMSE** while reversibly subsumption-pruning fixed-depth `P1^4`), and reuses `P1_1` inside `TWOREG[P1_1]` (**`5.91×` faster parity discovery**: `47,600 → 8,064` work, `343 → 49` schedules; **`100%` / `0.000` NRMSE** on unseen 27-node odd-cycle graphs).
   - **Continuous PDE Dialect:** Discovers Graph Laplacian `P1_3 = SUB(x0, NBR_MEAN(x0))` and Level-2 Biharmonic `P2_4 = P1_3(P1_3(x0))`, solving unseen 28-node nonlinear biharmonic reaction PDEs (`T3`) at **`100%` (`0.082` NRMSE)**.
   - **Morphological Dialect + Residual-Directed Beam:** Discovers `P1_5 = NBR_MAX(NBR_MAX(x0))` and lifts Wall-2 `M4` (`T4`) to **`80%`** (vs. `0%` Greedy Level-0).
   - **Dialect Scoping vs. Library Bloat:** With 8 injected legacy distractors, `HASA_LangV2_Full` reaches **`82.5%` solve rate (`0.0%` null FD, `0.175` NRMSE, `16,604` work, `2.5` active dialect)** vs. `Unpruned_Bloat_Library` (`65.0%` solve, **`40.0%` null FD**, `0.351` NRMSE, `38,398` work, `0.0%` on alien `T6`).

2. **Wall 1 Resolution — `6.91×` Lower Upfront Setup Cost ([`run_lang_v2_benchmark.py`](run_lang_v2_benchmark.py)):**
   - Selective surrogate meta-training cuts `F_dir` **`5.75×`** (`1,478,170 → 256,953`) and `F_total` **`6.91×`** (`2,034,698 → 294,455`), while cutting online work `-21.5%` (`27,410 → 21,512`) and preserving **`92.5%` unseen solve rate** and **`0.0%` null FD** on `M1`–`M8`.
   - Survives `e27a8c94`'s `537,600` shared ceiling (**`10.46` solved** vs. `0.00` in `77a4da4a`), beats every fixed arm by `1.5M` (**`51.84` solved**), and reaches **`116.34` solved** at `3.0M`.

3. **Preserved Negative Results & Open Walls ([`OPEN_WALLS.md`](OPEN_WALLS.md)):**
   - `T5_morphological_abs_transfer` (`|NBR_MAX^2(x0) - NBR_MAX(x1)|`): `0%` solved (zero marginal linear correlation before `ABS`).
   - Cold zero-prior `M4` in Part 2 (without morphological dialect): remains `40%`.

## Deliverables & Replay

- 4-page PDF brief: [`Self_Abstracting_Lang_V2_Report.pdf`](Self_Abstracting_Lang_V2_Report.pdf)
- Results: [`results/lang_v2_benchmark.json`](results/lang_v2_benchmark.json), [`results/LEADERBOARD.tsv`](results/LEADERBOARD.tsv)
- Tests: `pytest -v benchmarks/self_abstracting_lang_v2/test_lang_v2.py` (4/4 green; 13/13 green across all three SGL benchmarks)
- Replay: `bash replay.sh`
