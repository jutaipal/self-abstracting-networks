# Verbatim Prompt Log — Self-Abstracting Graph Language V2 (2026-12-31)

## Verbatim User Prompts

> in short, did it work?

> OK, can you go on with the language building?

## Linked Commit & Branch (Verified on `origin`)

- **`self-abstracting-lang-v2`**: `5ae6aad3549dfc8e98d4b07423c1ec2681d1dc43` (branched from `adaptive-recursive-sgl@77a4da4a`)
  - `benchmarks/self_abstracting_lang_v2/lang_v2.py` — Unified Level 0–3 IR (DAG macros, first-class unbounded `FIXPOINT`, primitive-accelerated `TWOREG_LOOP`), `DialectLibrary` with context-conditioned scoping & reversible subsumption pruning, and Residual-Directed Non-Greedy Beam.
  - `benchmarks/self_abstracting_lang_v2/language_builder.py` & `run_lang_v2_benchmark.py` — Multi-domain progressive language builder (Go + Parity + Biharmonic PDE + Morphological Max-Plus, 82.5% unseen solve rate at 16.6k work & 0.0% null FD vs. 65.0% / 40.0% null FD unpruned bloat; 5.91x Go P1->TWOREG parity transfer speedup) + Part 2 Selective Surrogate Director cutting total setup 6.91x (2.03M -> 294k, surviving e27a8c94's 537.6k shared ceiling with 10.46 solved vs. 0.00 in 77a4da4a).
  - `benchmarks/self_abstracting_lang_v2/test_lang_v2.py` — 4/4 new tests green (13/13 across all three SGL benchmarks).
  - `benchmarks/self_abstracting_lang_v2/Self_Abstracting_Lang_V2_Report.pdf` — Visually verified 4-page PDF brief + 300-DPI figures, `README.md`, `MISSION.md`, `OPEN_WALLS.md`, `LEADERBOARD.tsv`, `replay.sh`.
