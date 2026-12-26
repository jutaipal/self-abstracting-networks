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
- **Practice #1 Real Measured Yeast Promoter Expression Champions (GAME-verified, promoted from `pilot/prixfixe-biophys-v2-statmech` & `pilot/prixfixe-3d-pfmc2-yeast`):**
  - Core architectural advance ([`models_v2.py`](benchmarks/dream_prixfixe_biophys/models_v2.py), [`models_3d.py`](benchmarks/dream_prixfixe_biophys/models_3d.py)): **`StrandEquivariantStem`** (double-stranded motif scanning preserving exact $5'\to 3'$ TSS orientation) + differentiable exact $O(L)$ **`ThermodynamicStericLayer`** (1D hard-core steric-exclusion statistical mechanics partition function, verified to `2.22e-16` vs. brute-force; delivers `+0.0852 R²` standalone on raw DNA) + differentiable de novo 3D B-DNA **`Helical3DStericLayer`** (10.5-bp helical phasing).
  - **Vaishnav et al. 2022 ($N = 2{,}675$):** `hybrid(statmech_v21_1d + multi_kmer_polyAT_ridge)` — **`test_R² = +0.6583`** (`r = 0.8115`, `ρ = 0.8135`, `MSE = 5.4794`, **-17.1% MSE** vs. `biophys_joint_hybrid` `+0.5876`). `hybrid(statmech_3d_denovo + mk)` reached highest rank correlation (`ρ = 0.8184`, `R² = +0.6572`). *Negative finding preserved:* directly injecting the 17-TF *S. cerevisiae* PDB `.pfmc2` prior hurt at $N = 1{,}634$ (`+0.6141`) because missing glucose-active GRFs (`Reb1`, `Abf1`, `Rsc3`) + inactive condition-specific TFs diluted the small-$N$ head.
  - **de Boer et al. 2019 ($N = 8{,}033$, 3$\times$ scaling panel):** `hybrid(statmech_v21_1d + statmech_3d_denovo + mk_ridge)` — **`test_R² = +0.7944`** (`r = 0.8916`, `ρ = 0.8908`, `MSE = 3.8430`, **-15.2% MSE** vs. `prixfixe_legnet_pure` `+0.7576`). Standalone `legnet_statmech_v2` remains the best single model (`+0.7808`, `r = 0.8840`, **-9.6% MSE** vs. `prixfixe_legnet_pure`).
  - **DREAM 2022 6.7M GPU Pipeline (`ready_for_gpu`):** `benchmarks/dream_prixfixe_biophys/train_dream_6m_gpu.py` (default `--arch statmech_v2`, 2.87M params at `c=256, b=6`, official 9-subset weighted private-leaderboard scorer + GAME HTTP export; `--smoke-test` verified `max_abs_diff = 0.00e+00`).
  - **GAME Native == Local HTTP verified (`max_abs_diff = 0.00e+00`) on all panels.**
- **Practice #2 Real Human WTC11 iPSC lentiMPRA & Boltable Foundation-Model Adapter (GAME-verified, promoted from `pilot/human-biophys-bolton-starrseq`):**
  - **Boltable [`BiophysStatMechAdapter`](benchmarks/biophys_bolton/biophys_adapter.py):** Zero-init residual adapter (`step0_diff = 0.0e+00`) for AlphaGenome / Borzoi / LegNet supporting STARR-seq/MPRA, Fiber-seq base-pair accessibility, sc-Multiome combinatorial TF overexpression (conditional $\mu_m(c)$), and TRIP-seq chromatin FiLM gating.
  - **Human WTC11 lentiMPRA (`200-bp` genomic enhancers/promoters, official chromosome-clean folds `1–8/9/10`, $N = 4000 / 1000 / 1000$):**
    - `frozen_trunk + bolt_on (+5k)` lifted frozen `human_legnet_pure` (`+0.3309`) → **`+0.3451`** (`r: +0.5810 → +0.5920`, `ρ: +0.4535 → +0.4776`).
    - Standalone `human_statmech_v21` (`+0.3552`, `ρ = +0.5001`) and **`human_statmech + 64-TF human TFin3D PFMC2 v0.3` (`+0.3572`, `-3.9% MSE`)** both beat `human_legnet_pure` standalone.
    - **`hybrid_human_biophys` Champion:** **`test_R² = +0.4084`** (`r = 0.6394`, `ρ = 0.5059`, `MSE = 0.6224`, **-11.6% MSE** vs. `human_legnet_pure`; GAME Native == Local HTTP verified `0.00e+00`).
- **Practice #3 Real Human GM12878 `chr20` 20× Fiber-seq & Zero-Shot Phased Diploid Allelic VEP (GAME-verified, promoted from `pilot/fiberseq-statmech-bolton` & `pilot/fiberseq-statmech-pfmc2-v2`):**
  - **Dataset:** Zenodo `23596422` (`chr20:1–41 Mb` train / `42–48 Mb` val / `49–63 Mb` held-out test: `800 × 500 bp` windows + `600` phased diploid het-SNPs `HP=1` vs. `HP=2`, `69` strong allelic + `391` held-out single DNA fibers).
  - **Massive leap over locked `TFin3D` prior best (`121tf_5base_3d_admc3`: `BCE = 0.35093`, `m6A bp r = 0.6125`, `acc50 r = 0.6238`, `VEP r = +0.0916`, strong `r = +0.1341..+0.1952`):**
    - **Best single model (`statmech_wide + 64TF human PFMC2 v0.3`, 42k):** **`m6A BCE = 0.34084`**, **`m6A bp r = 0.6811`** (**+0.0686 `r`** vs. `TFin3D` prior, +0.0042 vs. matched-RF `fiberseq_pure_cnn` `0.6769`), **`50-bp acc r = 0.6612`**, zero-shot single-molecule AUROC **`0.7733`** (vs. `pure_cnn` `0.7719`).
    - **Champion (`hybrid_ensemble w=(0.20, 0.24, 0.56)`):** **`m6A BCE = 0.34064`**, **`m6A bp r = 0.6830`** (**+0.0705 `r`** vs. `TFin3D` prior), **`50-bp acc r = 0.6607`**, zero-shot single-molecule AUROC **`0.7736`** (`fiberseq_pure_cnn` retained best zero-shot allelic VEP `+0.1211`, strong `+0.2494`; `hybrid_ensemble` `+0.1098`, strong `+0.2134`).
    - **GAME Native == Local HTTP verified (`max_abs_diff = 0.00e+00`).**
- **Practice #4 Multi-Cell Human lentiMPRA (`K562 + HepG2` → Few-Shot Unseen `WTC11` iPSC) with Cell-State Chemical Potentials $\mu_m(c)$ (GAME-verified, promoted from `pilot/human-3cell-conditional-mu`):**
  - **Strict cross-cell-line zero-canonical-overlap splits** (`K562` 3000/800/800 + `HepG2` 3000/800/800 + `73` shared fold-10 differential enhancers → unseen `WTC11` iPSC test `1000`).
  - **Part A (Joint `K562 + HepG2`):** `conditional_mu_pfmc2_64tf` beat `multitask_legnet_pure` on all 3 tasks: **`K562 R² = +0.3217`** vs. `+0.2569` (**`+0.0648 R²`**), **`HepG2 R² = +0.1919`** vs. `+0.1870`, **`Diff(K562 - HepG2) R² = +0.0042`** vs. `-0.0839` (`conditional_mu_statmech` hit highest differential `r = +0.3421` vs. `+0.3072`).
  - **Part B (Few-shot transfer to unseen `WTC11` iPSC, adapting ONLY 16 scalar chemical potentials $\mu_m(\text{WTC11})$ + 33-param linear head):**
    - `N = 100`: `cond_mu_sm` **`+0.2045`** (`r = +0.4730`) vs. `multitask_legnet_pure` head `+0.1752` (from-scratch `-0.0022`).
    - `N = 250`: **`cond_mu_pfmc2_64tf`** **`+0.2428`** (`r = +0.5046`, **`+39.0%` relative $R^2$** over `multitask_legnet_pure` transfer `+0.1747`; from-scratch `-0.0098`).
  - **GAME Native == Local HTTP verified (`max_abs_diff = 0.00e+00`).**
- **Pinned Companion Biophysics Trunk (`TFin3D@flagship`):**
  - Repository: `https://github.com/jutaipal/TFin3D`
  - Branch: `flagship`
  - Pinned commit SHA: `3e2c286` (includes 159-TF human `PFMC2` v0.3 atlas + `1KX5` nucleosome clash atlas, multi-species `generate_pfmc2.py`, 23-TF *S. cerevisiae* 3D `.pfmc2` v0.3 atlas with fungal ortholog transfer for `REB1`/`GCN4`/`CBF1`/`SPT15`/`SWI4`/`HSF1`, 3D steric envelope kernel, exact NumPy `pfmc2/transfer_matrix_statmech.py`, and gradchecked differentiable PyTorch $O(L)$ transfer-matrix + 1-step implicit finite-reservoir layer `pfmc2/torch_transfer_matrix.py`).

## Retracted Candidates (Gathering Strength on Branches)
- **`pilot/diff-varpro-orthogonal`** (retracted from `flagship` at `6dfc676`): differentiable closed-form Variable Projection (`torch.linalg.solve` inside autograd, `float64` `gradcheck` passed) improved $M_{\text{bg}} = 48$ `test_R2` (`0.8748` vs. `0.8481`) but trailed on primary $M_{50}$ (`25.8 / 25.6` vs. `29.6 / 31.3`) with fixed $\lambda = 1.0$. Retracted to its own branch until CV-tuned $\lambda$ / scheduling beats `interleaved_peel_joint_refine` on $M_{50}$.

## Related Theory
- [`jutaipal/reasoning_helper/THEORY_OF_EXPERIMENTAL_SCIENCE.md`](https://github.com/jutaipal/reasoning_helper/blob/main/THEORY_OF_EXPERIMENTAL_SCIENCE.md) (backed by compiler-verified Lean 4 proofs).
