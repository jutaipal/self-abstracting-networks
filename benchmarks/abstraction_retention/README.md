# SAN Learned Abstraction Retention, Dormant Composition & Sound Certification

Continues from `learn-abstraction-granularity@ca780e48` on isolated research branch `learn-abstraction-retention` (`main` untouched).

## Scientific Objective

Determine whether a Self-Abstracting Network (SAN) can learn **which abstractions are worth preserving for future problems—including those that provide little or negative immediate two-part MDL compression—using SAN itself to learn retention decisions from disjoint cross-problem experience**.

## Key Contributions & Review Findings Addressed

1. **Lean 4 Machine-Verified Theory (`proofs/AbstractionRetentionTheory.lean`, 0 `sorry`, Lean 4.16.0):**
   - `finite_inflationary_termination` & `fixpoint_stable_all_future` (termination in $\le M$ steps for arbitrary finite-rank inflationary scalar and 2-channel pair operators).
   - `banach_contraction_unique_fixpoint` & `affine_damped_is_strict_contraction` (batch-independent Banach certification for affine damped Markov operators).
   - `period2_oscillation_not_inflationary` & `period2_oscillation_not_contraction` (proves period-2 oscillation obstructs both inflationary and contractive certificates).
   - `dormant_abstraction_strict_dominance` & `dormant_beats_active_bloat` (exact separation between negative immediate two-part MDL and positive amortized future utility, and dominance of dormant storage over active bloat).
   - `observational_equivalence_passive_indistinguishability` & `active_query_resolves_equivalence`.
   - `hierarchical_depth_compression_3hop` ($b^2 + (b+1)^3 < b^6$ for all $b \ge 3$).

2. **Sound Batch-Independent Fixed-Point Certification (`sound_certifier.py` — Review Finding #3):**
   - Eliminates `train_batch` from the certifier API entirely (`certify_fixpoint_sound(macro, lib=..., params=...)`).
   - Strictly separates syntactic proofs (`syntactic_tarski_monotone`, `syntactic_finite_inflationary`, `syntactic_banach_affine`) from a fixed canonical adversarial stress suite (`C4`, `C6`, `K3+tail`, `C5`, star `K_{1,6}`, `K_{3,3}`, barbell, disconnected, `P9`) with per-graph period-2..8 oscillation detection and two-trajectory Lipschitz testing.
   - Audit result: **9/9** exact classification and 100% batch independence.

3. **General Observational Equivalence Disambiguation (`equivalence_and_whole.py`, `hierarchical_search.py` — Review Finding #1):**
   - Preserves competing observationally equivalent algorithms tying within `3.0 bits` on untouched `val_confirm` (`sum <-> mean`, `nbr_sum <-> nbr_mean`, `fixpoint <-> bounded`, and search-pool rivals), deduplicated by divergence on a varied-size/degree/periodic probe batch, and resolves ambiguity via 1 domain-valid active query.
   - Resolves fresh-seed `G9` sum-vs-mean collapse (`No_Equiv_Disambig` seed `22072`: `1.2775` -> `0.00466`; `Fixed_Coarse_Whole_Corrected` with general disambiguation: 5/5 seeds `0.00394 +/- 0.00203`, including `18071: 0.00434` and `22072: 0.00466`).

4. **Corrected Whole-Program Comparison (`equivalence_and_whole.py` — Review Finding #2):**
   - Preserves `FixPoint` recursion inside whole-program macros, supports arbitrary reasonable input arity (`n_slots = 1..6+`) via typed `slot_kinds`, and strictly matches search budgets.
   - Upgrades whole-program solve rate from **3/15 (`Legacy`, mean RMSE `2.4396`)** to **8/15 (`Corrected`, mean RMSE `1.2257`)**, while exposing genuine structural failure on non-recursive counterexamples (`G4`: `2.1458`) and compositional tasks (`G11, G12, U1, U2, U3`).

5. **Exact Description Length vs. Heuristic Search Incentives (`retention_learner.py` — Review Finding #4):**
   - Reports exact uncontaminated two-part MDL (`ExactMDLReport`) separately from legacy heuristic bonuses (`Heuristic_DarkBonus_Legacy`) and SAN-learned expected future utility (`V_SAN(m) = +0.130*n_slots - 0.064*hop_span - 0.024`, Train $R^2=0.558$, LOO-CV $R^2=0.484$, Kraft Gain $=+13.25$ bits on disjoint meta-train `MT1–MT6`).
   - Retains 3 negative-immediate-MDL open fragments in the **Dormant Tier** (`mul(nbr_any($0), $1)`, `and_not(nbr_any($0), $1)`, `mul(and_not(nbr_any($0), $1), $2)`), avoiding the 3.75× MDL bloat of `Keep_All_Bloat` (`1313.4` vs `438.6` bits).

6. **Overcoming Hard Walls `G11` & `G12` + Unfamiliar Families `U1–U5` Without Supplying Solutions:**
   - **Phase 2 (15 signal + 2 null tasks):** `SAN_Learned_Retention` solves **13/15** (mean OOD RMSE **0.1616**, median **0.0000**, **2/2** null controls with 0 edits) vs `Immediate_MDL_Only` **4/15** (`1.5243`), `Heuristic_DarkBonus_Legacy` **8/15** (`0.8337`), `Keep_All_Bloat` **9/15** (`0.4802`), `Fixed_Coarse_Whole_Corrected` **8/15** (`1.2257`), `Fixed_Fine_g1_Matched` **4/15** (`1.7403`), and GPU `MPNN_GNN_3L/6L` **0/15** (`2.7980 / 2.8464`).
   - **Phase 3 (5 Fresh Seeds × 8 signal + 2 null tasks = 40 signal + 10 null runs):** `SAN_Learned_Retention` solves **37/40 (92.5%)** with **10/10** null controls at 0 edits, including **5/5** exact (`0.00000`) on Hard Wall `G11` (triangles, $g=13$), **3/5** exact on Hard Wall `G12` (3-hop `1-2-3-1`, $g=7$), and **20/20** exact across unfamiliar families `U1–U4`, vs `Immediate_MDL_Only` **16/40 (40.0%)**, `Fixed_Coarse_Whole_Corrected` **16/40 (40.0%)**, and `Keep_All_Bloat` **26/40 (65.0%)**.

## Files & Reproduction

- `proofs/AbstractionRetentionTheory.lean`: Machine-checked Lean 4 theorems (6 pillars, 0 `sorry`).
- `sound_certifier.py`: Batch-independent syntactic + adversarial fixed-point certifier.
- `equivalence_and_whole.py`: General observational equivalence preserver, corrected whole-program builder, arbitrary-arity instantiator, and exact two-part MDL accounting.
- `hierarchical_search.py`: `HierarchicalRetentionWriter` with Active/Dormant wake, hierarchical macro-on-macro & generic 2-channel pair composition, 3-layer Pioneer critic, and domain-valid active queries.
- `retention_learner.py`: Reversible decomposition harvester, disjoint `MT1–MT6` meta-experience collector, and SAN Kraft-MDL symbolic retention value learner.
- `unfamiliar_tasks.py`: Disjoint meta-train curriculum (`MT1–MT6`) and 5 unfamiliar problem families (`U1–U5`).
- `run_retention_benchmark.py`: Full 4-phase multi-seed benchmark driver.
- `test_abstraction_retention.py`: Unit tests (16/16 passing alongside existing repo tests).
- `results/retention_benchmark_results.json` & `LEADERBOARD.tsv`: Full raw numerical outputs.
- `SAN_Abstraction_Retention_Report.pdf`: 4-page *Nature*-style scientific brief with verbatim mission prompt.
- `OPEN_WALLS.md`: Honest documentation of all negative findings and remaining limitations.

Run `./replay.sh` to verify Lean 4 proofs, run all 16 unit tests, and regenerate the benchmark and PDF report.
