# Verbatim User Prompt — `self-abstracting-lang-v4`

- **Date (UTC):** 2027-01-01
- **Branch:** `self-abstracting-lang-v4`
- **Verified Commit:** `4d0e91afd7de91683b44492e0c747d6ea8516f2c` (`4d0e91af`)
- **Parent Branch / Commit:** `self-abstracting-lang-v3` (`517edc9d10e5649e8f31af6db5a494b097102ac5`)

## Verbatim Prompt
> OK, please go on

## Summary of Delivered Artifacts
- `benchmarks/self_abstracting_lang_v4/lang_v4.py` — Global graph reductions (`GLOBAL_MEAN`, `GLOBAL_MAX`, `GLOBAL_SUM`), edge-weighted `W_NBR_SUM`, `FIXPOINT_WEIGHTED_MINPLUS`, contractive 2-register `COUPLED_PDE_LOOP`.
- `benchmarks/self_abstracting_lang_v4/online_lang_v4.py` — `LifelongOnlineLangV4` with strict Anytime Telescoping Kraft-MDL online guard (`Null FD: 13.3% -> 0.0%`, `F_setup = 0`).
- `benchmarks/self_abstracting_lang_v4/esol_mol_benchmark.py` — Real-world Delaney ESOL (1,128 molecules, 277 Murcko scaffolds, 5 balanced scaffold-disjoint splits, zero tabular descriptors, shuffled-label real-molecule null control).
- `benchmarks/self_abstracting_lang_v4/Self_Abstracting_Lang_V4_Report.pdf` — 4-page visually inspected Nature-style report + 300-DPI figures + `OPEN_WALLS.md` + `replay.sh`.
