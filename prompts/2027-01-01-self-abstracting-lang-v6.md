# Verbatim User Prompt — `self-abstracting-lang-v6`

- **Date (UTC):** 2027-01-01
- **Branch:** `self-abstracting-lang-v6`
- **Verified Commit:** `fce9d802dab1c162727dbf14622cefd1625968d4` (`fce9d802`)
- **Parent Branch / Commit:** `self-abstracting-lang-v5` (`0b4b35cae82ac987da8702c09e2ae7618189c139`)

## Verbatim Prompt
> OK, please go on

## Summary of Delivered Artifacts
- `benchmarks/self_abstracting_lang_v6/mol_lang_v6.py` — 12-ch local electronic/ionization molecular IR + 3-Way Total-MDL Hybrid beating matched 12-ch Pure MPNN on ALL 3 MoleculeNet datasets (Lipophilicity R² 0.637 vs 0.634 / Cat 9.85% vs 11.07%; ESOL 0.826 vs 0.787; FreeSolv 0.758 vs 0.180) with 0.0% shuffled-label Null FD (0/15).
- `benchmarks/self_abstracting_lang_v6/multi_reg_fixpoint_v6.py` — Block-Jacobian JVP certified 2-register nonlinear AST `FIXPOINT(body_u, body_v)` synthesis solving 100.0% of Gray–Scott cubic, FitzHugh–Nagumo, and weighted coupled PDEs (0.058 mean NRMSE, 100% unstable distractor pruning, 0.0% Null FD).
- `benchmarks/self_abstracting_lang_v6/polymorphic_online_v6.py` — Low-rank 4-dim + Kraft-penalized (`+log2(2)`) anytime escalation polymorphic online agent lifting rare weighted/PDE solve from 40.0%/51.1% → 73.3% and overall 3×60-task solve to 86.7% (R4 = 94.5%) with 0.0% Null FD (0/36) and `F_setup = 0`.
- `benchmarks/self_abstracting_lang_v6/Self_Abstracting_Lang_V6_Report.pdf` — 4-page visually inspected Nature-style report + 300-DPI figures + `OPEN_WALLS.md` + `replay.sh`.
