# Open Walls, Honest Negative Results & Structural Limits (`hasa-graphlang`)

Recorded honestly so future iterations can directly target the exact remaining engineering and theoretical bottlenecks.

---

## Wall 1: Heterogeneous AST Kernel-Launch Overhead on GPU (`Exp. C`)

- **Measured result:** Grouping arbitrary mixed `GraphLang` ASTs (`Node`, `Edge`, `Pair`, `fix`) into structural templates crosses over from CPU to RTX 3060 GPU past $K = 512$ and reaches `1.26×` GPU32 speedup at $K = 2048$ (`165` structural groups, `3744 ms` vs `4716 ms`, `100%` health parity), compared to `4.83×`–`9.15×` when all $K = 4096$ candidates share a single homogeneous template.
- **Cause:** Each distinct structural template still dispatches a separate Python-driven PyTorch loop on CUDA; small structural groups ($P < 16$) are kernel-launch bound.
- **Next step:** Compile the top-level DAG of heterogeneous ASTs into a single fused Triton/CUDA bytecode kernel (or warp-specialized interpreter) so distinct AST bodies execute without per-op Python launch latency.

---

## Wall 2: Closure Granularity in Anti-Unification & 2-Channel Lifting

- **Measured result:** Plotkin/canonical anti-unification autonomously extracted `hop`, `min-plus relax`, `wave2`, `chain2`, and `shortest_dist` directly from solved ASTs. Two real structural subtleties emerged during development:
  1. **Inflationary closure hazard (discovered on `U4`):** When an overly aggressive wrapper filter rejected nested `call` patterns (`hop(hop($0, $1), $2)`), anti-unification fell back to the closed inflationary wrapper `max($0, hop(hop($0, $1), $2))`, which leaked seed `$0` on self-composition and scored `0/5` on 4-hop `U4`. Allowing nested non-trivial `call` compositions restored unclosed `sub_L2_1` and lifted `U4` from `0/5` to `5/5 (0.000 RMSE)`.
  2. **1-Channel to 2-Channel visited mask (`S1 -> sub_L1_frontier`):** Lifting Go-liberty boundary subtraction `and_not(hop(h, m), h)` into 2-channel `and_not(hop(a, m), max(a, b))` used an explicit idempotent mask-generalization rule (`h -> max(h, b)`).
- **Next step:** Learn multi-channel visited-mask lifts purely by anti-unifying two distinct solved tasks (1-channel shell + 2-channel shell) without any explicit lift rule.

---

## Wall 3: Higher-Order Period-$k$ Oscillations ($k \ge 3$) & Negative Edge Weights

- **Measured result:** `graphlang_runtime.py` detects and rejects `CONVERGED`, `TRUNCATED`, period-2 `OSCILLATED`, and `DIVERGED` fixpoints with `100%` parity across CPU and RTX 3060 (`N2` audit), and Lean 4 certifies `bellman_relax_monotone` for $w \ge 0$.
- **Limit:** Arbitrary period-$k$ ($k \ge 3$) limit cycles (e.g., 3-state cyclic shift) currently terminate as `TRUNCATED` at `max(n_nodes + 4, 96)` rather than early-aborting as `OSCILLATED`, and negative-weight edge cycles are outside our monotone Tarski lattice proof.
- **Next step:** Add Floyd tortoise-and-hare cycle detection inside `fix` ($O(1)$ extra memory) to catch arbitrary period-$k$ oscillations early, and certify negative-cycle witnesses directly via Bellman-Ford step $N+1$ change detection.

---

## Wall 4: Tree-Only Observational Equivalence vs. Unseen Triangle Counterexamples (`G1`)

- **Measured result:** On purely acyclic tree data (`G1`), 2-hop scalar parity and 2-channel `wave2` are mathematically identical on every tree; unless an odd-cycle probe is admitted into the task's query domain, MDL prefers the simpler scalar rule, which fails an unseen triangle counterexample (directly consistent with `FiniteHASA` Theorem 4).

---

## Wall 5: Scaling Beyond 2-Channel `Pair` State to Arbitrary $k$-Tuple / Dynamic Graph Rewriting

- **Scope limit:** `GraphLang` supports `Node`, `Edge`, `Pair` (2-channel coupled state), and `Scalar`. Graph algorithms requiring arbitrary $k$-channel states (e.g., Push-Relabel max-flow with height+excess+residual capacity, or dynamic graph coarsening/rewiring) will require lifting `Pair` to typed `Record`/`Tuple[T...]` fields and adding neural-guided beam search for deep open-ended synthesis.
