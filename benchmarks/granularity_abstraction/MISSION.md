# Mission: Learn the Granularity of Abstraction Itself

Status: **Completed initial multi-granularity & dark-valley discovery benchmark** on branch `learn-abstraction-granularity` (from `learn-graph-writing-rules@9cdeaa3f`).

## Decoupled Terrain vs. Vehicle

- **Terrain (solver-independent):** `granularity_tasks.py` (6 source tasks + 12 held-out transfer tasks across $g \in \{2, 3, 5, 7, 13\}$, including cross-family dark-valley transfer, granularity-mismatch split tests, recursion-wrong counterexamples, pure-noise honesty control, and two crisp hard walls), `pilot_dark_valleys.py`, and `LEADERBOARD.tsv`.
- **Vehicle (current SAN solver):** `ir.py`, `dark_valley_search.py`, `granularity_learner.py`.
- **Verification:** `test_granularity_abstraction.py` (4/4 green) + prior `benchmarks/graph_rule_learner/test_graph_rule_learner.py` (7/7 green) = 11/11 passing.

## Invariants vs. Crutches (with Replacement Triggers)

| Component | Classification | Replacement Trigger for Stronger Future Models |
|---|---|---|
| Zero pre-bundled `expand`, `shell`, `bridge`, `laplacian`, `parity`, `bfs`, `closure` | **Hard scientific invariant** | Never relax in discovery arms; only use explicit diagnostic arms (like `PairDiag` on `G11`) when isolating a theoretical boundary. |
| Strict `val_screen` vs. untouched `val_confirm` separation | **Hard scientific invariant** | Never relax; guarantees 0 false discoveries under dark-valley search. |
| Generalized Knaster–Tarski (scalar & product-lattice) / Banach certification | **Hard scientific invariant** | Extend to spectral-radius / Lyapunov certificates for nonlinear continuous recursions. |
| Fixed lookahead depth $L \in \{3..6\}$ + 4-signal heuristic beam | **Current crutch** | Replace with learned neural/program-synthesis proposal policy or hierarchical macro-on-macro composition to crack $g \ge 7$ double-dark chains (`G12`). |
| Supplied 2-channel disjoint wave constructor in `PairDiag` | **Diagnostic crutch (explicitly separated)** | Replace with true 1-op composition over `pair`/`fst`/`snd` so SAN discovers coupled 2-channel recursions (`G11`) autonomously from scratch. |
