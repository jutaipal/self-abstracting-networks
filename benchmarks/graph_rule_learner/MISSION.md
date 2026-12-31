# Mission: Learn the Graph-Writing Rules Themselves

Status: **Completed initial Level 1 / Level 2 / Level 3 benchmark & active falsification** on branch `learn-graph-writing-rules` (from `generative-graph-writer@3b4c2262`).

## Decoupled Terrain vs. Vehicle

- **Terrain (solver-independent):** `tasks.py` (9 source tasks + 14 held-out transfer tasks across sizes, topologies, non-recursive counterexamples, continuous noisy fixed points, regime switches, pure noise control, $\mathbb{Z}_2$ parity wall, and real Delaney ESOL molecules), `go_pilot.py` (exact pinned Go 5A from `019edf7c` + Capped-2 counterexample), and `LEADERBOARD.tsv`. Future stronger solvers can replace `graph_writer.py` / `meta_policy.py` directly against the exact same locked tasks and `LEADERBOARD.tsv`.
- **Vehicle (current SAN solver):** `graph_ir.py`, `graph_writer.py`, `meta_policy.py`, `active_query.py`, `neural_pioneer.py`.
- **Verification:** `test_graph_rule_learner.py` (7/7 invariant tests green).

## Invariants vs. Crutches (with Replacement Triggers)

| Component | Classification | Replacement Trigger for Stronger Future Models |
|---|---|---|
| Zero supplied BFS / closure in discovery arm | **Hard scientific invariant** | Never relax; supplied primitives belong strictly in Level-1 ceilings. |
| Strict `val_screen` vs. untouched `val_confirm` split | **Hard scientific invariant** | Never relax; prevents Pioneer/screening overfitting. |
| Tarski/Banach fixed-point admissibility check | **Hard scientific invariant** | Extend (do not weaken) to multi-channel / signed-state / spectral-radius certificates. |
| Greedy 1-step candidate generation + linear Layer Cake scorer | **Current crutch** | Replace with multi-step neural/symbolic lookahead or learned compositional grammar transition policy once it beats `L3_MacrosOnly` on `T9`, `T11`, `T13`, `T14` at matched budget. |
| Evolutionary random-walk query synthesizer | **Current crutch** | Replace with differentiable/constraint-guided graph synthesis when targeting complex structural invariants (e.g., girth, parity, chromatic number). |
| Coordinate grid + golden-section leash fit for `gamma` | **Current crutch** | Replace with implicit differentiation (DEQ / adjoint) when graphs have $\ge 3$ simultaneous continuous internal parameters. |

## Active Frontier Index

- `learn-graph-writing-rules` (this branch): `benchmarks/graph_rule_learner/` — Level 2 autonomous DAG recursion discovery + Level 3 cross-problem macro transfer + active query synthesis.
- `generative-graph-writer` (`3b4c2262`): `benchmarks/generative_graph_writer/` — untouched prior synthetic edit-ranking & exact Go version-space probe.
- `particular-graph-writer` (`b3aec1ed`): `benchmarks/particular_graph_writer/` — untouched state-weighted physical graph compiler.
- `san-primitives-lens-compose` (`019edf7c`): supplied Level-1 universal graph-walk primitives (`san/hasa/graph_primitives.py`).
