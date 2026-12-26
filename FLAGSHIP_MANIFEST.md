# Flagship Trunk Manifest (`self-abstracting-networks@flagship`)

This `flagship` branch is the consolidated trunk combining:
- **Commander's Intent & Scoreboard (`main`):** [MISSION.md](MISSION.md), [LEADERBOARD.tsv](LEADERBOARD.tsv), [AGENTS.md](AGENTS.md), [RESEARCH_SUMMARY.md](RESEARCH_SUMMARY.md).
- **Rung 1 $\text{IC}_{50}$ ($M_{50}$) Algorithm Evaluator (`algo-eval-ic50`):** `benchmarks/algo_eval_ic50/` (including `eval_ic50.py`, `enumerate_algos.py`, `test_joint_refine.py`, and the pure-NumPy `pilot_wide_orthogonal_peel.py`).
- **Pinned Companion Biophysics Trunk (`TFin3D@flagship`):**
  - Repository: `https://github.com/jutaipal/TFin3D`
  - Branch: `flagship`
  - Pinned commit SHA: `3434cc2` (includes 121-TF `PFMC2`/`ADMC2`/`ADMC3` atlas, 3D steric envelope kernel, `1KX5` nucleosome model, exact NumPy `pfmc2/transfer_matrix_statmech.py`, and gradchecked differentiable PyTorch $O(L)$ transfer-matrix + 1-step implicit finite-reservoir layer `pfmc2/torch_transfer_matrix.py`).

## Related Theory
- [`jutaipal/reasoning_helper/THEORY_OF_EXPERIMENTAL_SCIENCE.md`](https://github.com/jutaipal/reasoning_helper/blob/main/THEORY_OF_EXPERIMENTAL_SCIENCE.md) (backed by compiler-verified Lean 4 proofs).
