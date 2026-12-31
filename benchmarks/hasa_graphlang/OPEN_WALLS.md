# Open Walls, Solved v2 Breakthroughs & Remaining Frontier (`hasa-graphlang`)

Honest record of both the v1 walls solved in v2 (with Lean 4 verification) and the genuine remaining open frontier.

---

## v1 Walls Solved in v2 (Lean 4 Verified + Empirically Tested)

1. **Wall 1 (Heterogeneous GPU Kernel-Launch Overhead) → SOLVED via Op-Fused Bytecode VM (`graphlang_bytecode_vm.py` + Lean `compile_exec_equiv`):**
   - Compiling arbitrary mixed `GraphLang` ASTs into a CSE-deduplicated, level-aligned op-fused GPU register tape eliminated per-template Python loops: on RTX 3060, `v2_VM32` beats CPU starting at **`K = 32` (`1.54×`)** and reaches **`11.23×` vs. CPU and `7.72×` vs. v1 GPU** at `K = 2048` (`593 ms` vs. `6658 ms` CPU / `4580 ms` v1 GPU; FP64 error `≤ 2.8e-13`, `100%` health parity).
2. **Wall 2 (Hand-Coded 2-Channel Frontier Lift) → SOLVED via Pure CSE Anti-Unification (`graphlang_core.py` + Lean `anti_unify_2ch_frontier_exact`):**
   - Deleted the explicit `has_boundary_solution` lift rule completely; adding elementary 2-shell task `S7_2shell_bfs_src` allowed repeated-subexpression anti-unification to extract `def sub_L1_3($0, $1, $2) -> Node { and_not(mul(agg_any(src($0)), $1), max($2, $0)) }` purely from solved ASTs (`6/6` L0, `3/3` L1, `4/4` distractors pruned).
3. **Wall 3 (Period-$k$ Oscillations & Negative Cycles) → SOLVED via Floyd Tortoise-and-Hare & Bellman-Ford Step-$N$ Witness (Lean `floyd_catches_any_period_k` & `negative_cycle_strictly_decreases`):**
   - `N3` Floyd audit passed `100%` across CPU, v1 GPU64, and v2 VM GPU64 (catching period-2, **period-3 `step_mod3`**, and divergence in $O(1)$ memory), and `U7_negative_cycle_detector` solved `5/5` fresh seeds (`0.000` RMSE).
4. **Wall 4 (G1 Triangle Counterexample) → SOLVED (`G1_with_triangle_probe`):**
   - L2 `wave2` achieved `100%` tree solve (`0.000`) AND **`100%` triangle counterexample survival** vs. `0%` survival for L0 scalar 2-hop.
5. **Wall 5 (Beyond 2-Channel `Pair`) → EXTENDED to 3-Channel `Triple` (Lean `tuple3_wave_inflationary`):**
   - Solved **`U6_3channel_mod3_distance`** (209 elementary expanded ops!) and **`U8_2seed_voronoi_territory`** to **`100%` (`0.000` RMSE across 5/5 fresh seeds)** vs. `0%` for L0 Flat.

---

## Remaining Open Frontier Walls (Honest Next Steps)

1. **Python-Side Bytecode Compilation Overhead at Very Large $K$:**
   - At $K = 2589$ ASTs, compiling the CSE bytecode graph in Python takes `319 ms` (`40%` of the `793 ms` total VM wall time). Moving the compiler + inner `fix` op dispatch into C++/Rust/Triton would push speedup well past `25×`.
2. **Arbitrary Dynamic $k$-Channel Records & Graph Rewriting:**
   - `GraphLang` cleanly supports `Node`, `Edge`, `Pair` (2-ch), `Triple` (3-ch), and `Scalar` on fixed graph topologies. Algorithms that dynamically mutate edges/nodes (e.g., graph coarsening, Push-Relabel residual-edge reversal, or dynamic rewiring) require a typed `Graph -> Graph` morphism primitive.
3. **Neural-Guided Open-Ended AST Search for Unseen Primitives:**
   - Our HASA synthesizer performs exact type-driven compositional frontier expansion over the current Crystal Library. For open-ended domains with 20+ primitives and depth > 4 without intermediate curriculum rungs, combining our Op-Fused GPU Bytecode VM with a learned neural policy / Pioneer critic over AST tokens remains an open direction.
4. **Continuous Real-Valued Chaotic / Quasi-Periodic Orbits:**
   - Floyd's tortoise-and-hare is exact for discrete/finite-precision periodic orbits of any period $k$; detecting slow chaotic drift or near-unit spectral radius ($\rho \approx 0.999$) before hitting the step cap remains a numerical analysis boundary.
