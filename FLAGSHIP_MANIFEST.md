# Flagship Trunk Manifest (`self-abstracting-networks@flagship`)

## Reversible Promotion & Retraction Policy (*Auftragstaktik*)

- **`flagship` holds ONLY the current best verified model** on [LEADERBOARD.tsv](LEADERBOARD.tsv).
- **Promotion rule:** A candidate developed on a feature/pilot branch is promoted to `flagship` (via an atomic, revertible merge/commit) **only when it strictly beats the current `flagship` champion** on the locked scoreboard without violating any integrity constraint in [MISSION.md](MISSION.md).
- **Retraction rule:** Any candidate that underperforms the current champion—even if mathematically promising—**retracts to its own branch to gather strength** rather than staying on `flagship`. Every promotion must remain cleanly reversible (`git revert` / branch pointer) if a regression is later discovered.

## Current Flagship Champions
- **Commander's Intent & Scoreboard:** [MISSION.md](MISSION.md), [LEADERBOARD.tsv](LEADERBOARD.tsv), [AGENTS.md](AGENTS.md), [RESEARCH_SUMMARY.md](RESEARCH_SUMMARY.md).
- **Rung 1 $\text{IC}_{50}$ ($M_{50}$) Champion:** `interleaved_consolidated` (`benchmarks/algo_eval_ic50/test_rung1_consolidate.py`; $M_{50,\text{rec}} = 33.4$, $M_{50,\text{ratio}} = 43.2$ — 10$\times$ above `cnn_sgd` $6.5 / 4.3$, Oracle $> 48$).
- **Rung 2 3-Way Mix Champion:** `mixed_3way_interleaved` (`benchmarks/algo_eval_ic50/test_rung2_interleaved_bridge.py`, promoted from `pilot/rung2-interleaved-bridge`; **`M50_rare > 40`**, **`M50_rare_r > 40`**, `mean_test_R² = 0.9340` vs. Oracle `0.955`, `sup_rec = 1.00`, `exc_rec = 0.81`, `M_bg = 40`: `rare = 0.67`, `R² = 0.9705`).
- **Rung 3 3D Helical Steric & Co-Binding + Rare Hybrid Champion (GAME-verified):** `tfin3d_diff_tm_hybrid` (`benchmarks/algo_eval_ic50/rung3_3d_steric_game.py`, promoted from `pilot/rung3-full-hybrid`; **`test_R² = 0.9453`** vs. Oracle `0.9618`, **`rare_rec = 0.75`**, **`clash MAE = 0.042`**, **`cobind MAE = 0.059`** vs. `naive_1d_overlap` `0.735`, `additive_pwm_ridge` `0.417`, `cnn_sgd` `0.408`; Native == Local GAME HTTP verified `0.00e+00`).
- **Practice #1 Real Measured Yeast Promoter Expression Champions (GAME-verified):**
  - **Vaishnav et al. 2022 ($N = 2{,}675$):** `biophys_joint_hybrid` (`benchmarks/algo_eval_ic50/practice1_speculative_yeast.py`, promoted from `pilot/practice1-real-yeast-game`) — **`test_R² = +0.5876`** (`r = 0.7667`, `ρ = 0.7881`, **-25.1% MSE** vs. `kmer6_ridge` `+0.4498` and `cnn_sgd_tuned` `+0.4417`). Replacing max-1-site with biophysical `logsumexp` + `sum_occ` + poly(dA:dT) alone lifted the 40-PWM model from `+0.2809` $\to$ `+0.5092`.
  - **de Boer et al. 2019 ($N = 8{,}033$, 3$\times$ scaling panel):** `hybrid(prixfixe_legnet_biophys + multi_kmer_polyAT_ridge)` (`benchmarks/dream_prixfixe_biophys/stage1_prixfixe_biophys_game.py`, promoted from `pilot/dream-prixfixe-biophys`) — **`test_R² = +0.7655`** (`r = 0.8750`, `ρ = 0.8755`, `MSE = 4.3821`, **-23.0% MSE** vs. prior champion `biophys_joint_hybrid` `+0.6955` / `5.6901`, **-3.3% MSE** vs. `prixfixe_legnet_pure` `+0.7576` / `4.5303`, and ahead of `hybrid(legnet_pure + mk_ridge)` `+0.7639` / `r = 0.8741`).
  - **DREAM 2022 6.7M GPU Pipeline (`ready_for_gpu`):** `benchmarks/dream_prixfixe_biophys/train_dream_6m_gpu.py` (full 2.81M-param `PrixFixeLegNetBiophys` vs. `PrixFixeLegNetPure`, official 9-subset weighted private-leaderboard scorer + GAME HTTP export; `--smoke-test` verified `max_abs_diff = 0.00e+00`).
  - **GAME Native == Local HTTP verified (`max_abs_diff = 0.00e+00`) on all panels.**
- **Pinned Companion Biophysics Trunk (`TFin3D@flagship`):**
  - Repository: `https://github.com/jutaipal/TFin3D`
  - Branch: `flagship`
  - Pinned commit SHA: `3434cc2` (includes 121-TF `PFMC2`/`ADMC2`/`ADMC3` atlas, 3D steric envelope kernel, `1KX5` nucleosome model, exact NumPy `pfmc2/transfer_matrix_statmech.py`, and gradchecked differentiable PyTorch $O(L)$ transfer-matrix + 1-step implicit finite-reservoir layer `pfmc2/torch_transfer_matrix.py`).

## Retracted Candidates (Gathering Strength on Branches)
- **`pilot/diff-varpro-orthogonal`** (retracted from `flagship` at `6dfc676`): differentiable closed-form Variable Projection (`torch.linalg.solve` inside autograd, `float64` `gradcheck` passed) improved $M_{\text{bg}} = 48$ `test_R2` (`0.8748` vs. `0.8481`) but trailed on primary $M_{50}$ (`25.8 / 25.6` vs. `29.6 / 31.3`) with fixed $\lambda = 1.0$. Retracted to its own branch until CV-tuned $\lambda$ / scheduling beats `interleaved_peel_joint_refine` on $M_{50}$.

## Related Theory
- [`jutaipal/reasoning_helper/THEORY_OF_EXPERIMENTAL_SCIENCE.md`](https://github.com/jutaipal/reasoning_helper/blob/main/THEORY_OF_EXPERIMENTAL_SCIENCE.md) (backed by compiler-verified Lean 4 proofs).
