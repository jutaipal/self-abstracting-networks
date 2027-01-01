# Verbatim User Prompt — `self-abstracting-lang-v7`

- **Date (UTC):** 2027-01-01
- **Branch:** `self-abstracting-lang-v7`
- **Verified Commit:** `4def241b57a20fc569e8743194d887b49b5912f6` (`4def241b`)
- **Parent Branch / Commit:** `self-abstracting-lang-v6` (`fce9d802dab1c162727dbf14622cefd1625968d4`)

## Verbatim Prompt
> OK, do easy things first, then the harder, give prompt to astra if needed

## Summary of Delivered Artifacts
- `benchmarks/self_abstracting_lang_v7/polymorphic_online_v7.py` — [Easy] 3-way Kraft cascade (`+log2(n_tries)`), adaptive dominated-arm pruning, and cross-episode macro promotion (`91.1%` overall & `91.1%` weighted/PDE, Round 5 = `97.2%`, `0.0%` FD across all 36 nulls, `F_setup = 0`).
- `benchmarks/self_abstracting_lang_v7/diff_fixpoint_v7.py` — [Medium] Differentiable Projected-Adam 2-reg AST refinement with live Block-JVP barrier (`OffGrid_FHN 0.066 -> 0.034`, `OffGrid_Weighted 0.276 -> 0.122`, honest bifurcation wall on `OffGrid_GrayScott 0.556`, `0.0%` FD).
- `benchmarks/self_abstracting_lang_v7/mol_cls_sparse_v7.py` — [Harder] Binary Bernoulli/Logistic Kraft-MDL on BACE (`1,512` mols: AUROC `0.764` vs `0.754` MPNN) & BBBP (`2,034` mols: 2-term Crystal alone `0.841 ± 0.025` vs `0.833 ± 0.056` MPNN, `0.0%` shuffled-label FD) + Sparse Edge-Index GPU kernel at `V = 256` (`5.0e-7` dense equivalence, `10.13x` memory reduction, `100%` solve, `0.0%` FD).
- `benchmarks/self_abstracting_lang_v7/ASTRA_HANDOFF_PROMPT.md` & `Self_Abstracting_Lang_V7_Report.pdf` — Self-contained adversarial audit / v8 handoff prompt for Astra + 4-page visually inspected report.
