# Verbatim User Prompt — `self-abstracting-lang-v5`

- **Date (UTC):** 2027-01-01
- **Branch:** `self-abstracting-lang-v5`
- **Verified Commit:** `0b4b35cae82ac987da8702c09e2ae7618189c139` (`0b4b35ca`)
- **Parent Branch / Commit:** `self-abstracting-lang-v4` (`4d0e91afd7de91683b44492e0c747d6ea8516f2c`)

## Verbatim Prompt
> OK, please give commit IDs and go on

## Summary of Delivered Artifacts
- `benchmarks/self_abstracting_lang_v5/certified_fixpoint_v5.py` — Contractivity-certified AST `FIXPOINT(body_ast)` compiler via 6-step GPU JVP power iteration (`100.0%` solve, `0.033` NRMSE, `100.0%` unstable AST pruning, `0.0%` null FD).
- `benchmarks/self_abstracting_lang_v5/mol_lang_v5.py` — Higher-order molecular graph language (GPU APSP topological distances + safe dimensionless ratios) across 3 real MoleculeNet datasets (ESOL 1,128 mols, FreeSolv 642 mols, Lipophilicity 4,198 mols; 5 Murcko scaffold splits each; `0.0%` shuffled-label real-molecule FD on all 3).
- `benchmarks/self_abstracting_lang_v5/polymorphic_online_v5.py` — Domain-polymorphic `F_setup = 0` lifelong online agent over 3 × 60 heterogeneous node/weighted-PDE/real-molecule tasks (`0.0%` FD across all 36 nulls, `81.1%` vs `78.3%` static).
- `benchmarks/self_abstracting_lang_v5/Self_Abstracting_Lang_V5_Report.pdf` — 4-page visually inspected Nature-style report + 300-DPI figures + `OPEN_WALLS.md` + `replay.sh`.
