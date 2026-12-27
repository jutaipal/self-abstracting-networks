# Open Capability Walls & Clues for Future Models (`self-abstracting-networks`)

Per [AGENTS.md](AGENTS.md) (*"Mark where you gave up because it was too hard—and leave clues"*), this file records promising paths that hit a current mathematical, optimization, or engineering wall—explicitly separated from falsified dead ends—so stronger future models do not inherit today's limits as scientific conclusions.

---

## Wall 1 (LARGELY CRACKED in Stage 1 — Residual `High` Tail Gap `0.3176` vs `0.3511`) — DREAM 6.7M Native `High`-Expression Tail Regression
- **Progress (`flagship@3d0349b`, `models_v3_admc2.py`):** Adding L1-gated double-centered `.admc2` adjacent-dinucleotides + an unnormalized direct ProBound/thermodynamic additive skip (bypassing `LayerNorm`) recovered **`+0.0511`** on DREAM 6.7M native `High` (`0.2665 → 0.3176`) while sweeping the entire benchmark to a new single-model champion (**`P_score = 0.7656`, `S_score = 0.8205`, `All r² = 0.9143`, `Challenging = 0.8808`, `Tiling = 0.8830`, `Yeast = 0.7220`**).
- **Remaining gap:** Native `High` (`0.3176`) still trails `pure_dir` (`0.3511`) by `-0.0335`, confirming the clue below: hard-core steric saturation (`L/w = 10`) and `E.clamp(-15, 15)` still compress ultra-dense homotypic clusters on native yeast promoters. Unclamped `logZ` + adaptive soft-core overlap remains the cleanest next unlock.

---

## Wall 2 — Bridging Sleep-Reorganization's De Novo Win (`+26.1` pts on `PWM64`) onto Regularized Biophysical Flagship Models
- **Goal:** Transfer the massive de novo gains of Post-Wake Sleep Reorganization (`+26.1` pts `Test R²` and `2.8×` more rare human TFs on `PWM64` `M1 = 256`; `+12.2` pts on `M1 = 64` 16-TF DNA) onto Practical Flagship architectures (`PrixFixeLegNetStatMechV2` / `BiophysStatMechAdapter`) on real measured genomic data.
- **Where I stopped:** On small-$N$ real yeast (`Vaishnav 2022`, $N = 1{,}634$ train), bolting Sleep (`sleep_physarum_drop`) onto `PrixFixeLegNetStatMechV2` gave only `+0.0004` Hybrid $R^2$ (`+0.6610` vs `+0.6606` matched 44-ep, `ColSp = 0.139` vs `0.000`), and widening to `M = 48` hurt (`+0.6505`) because the model already had strong structural regularization (`ThermodynamicStericLayer + LayerNorm + BatchNorm + Dropout`) and tiny $N$.
- **Clues toward a solution:** Sleep Reorganization's gains scale **monotonically with motif diversity $K$ and overparameterization $M_1 / K$**: `+0.0004` at regularized $N=1.6\text{k}$ yeast → `+0.122` at $K=16, M_1=64$ de novo DNA → **`+0.261`** at $K=64, M_1=256$ de novo human TFs! Furthermore, on `PWM64`, unshielded `physarum_drop` over-pruned (`ColSp = 0.643`, wiping out rare TFs to `3.33/16`), whereas **SNR-gated 2-hit shielding (`cos(gA_col, gB_col) > 0.35`) + Small-World Connection Laplacian + Waved Lateral Inhibition** jumped to `Test R² = +0.5122`, `SNV r = +0.5948`, `12.0/16` rare TFs—yet kept `ColSp = 0.004` (high flank clutter `0.260` vs `0.166` unshielded).
- **Likely unlock:** (a) Apply Sleep Reorganization on **large-$N$, high-motif-diversity real human datasets** (`K562 lentiMPRA 78k`, `GM12878 Fiber-seq 25k`) with **Cycle-0 random-DNA variance silence** (PR #6) to eliminate flank clutter without blind weight deletion, and (b) test **converged Wake** (150+ ep) on `PWM64` so Wake symmetry-breaking is separated from post-memorization reorganization.
- **Smallest discriminating experiment:** Run `Cycle-0 random-DNA variance silence` + `Post-Wake SNR-2hit Physarum` on `fiberseq_ddg_121tf_1kx5_c96` (`GM12878 chr20`) and measure zero-shot het-SNP `VEP` and external `ADASTRA` ASB correlation against `flagship` (`VEP = +0.1472`, `ADASTRA = +0.0822`).

---

## Wall 3 (CRACKED at `N = 100, 250` in Stage 2!) — Few-Shot Unseen Cell-Type Transfer (`K562 + HepG2 → WTC11`)
- **Progress (`flagship@ff3ac80`, `human_160tf_combing_transfer_gpu_game.py`):** Pre-loading all **160 Tier 1–4 human `TFin3D` raw-$\Delta\Delta G$ TFs** + 32 plastic `.admc2` de novo motifs + split-batch gradient-SNR combing inside `JointCondStatMech160TF` **beat ALL locked baselines** at `N = 100` (`+0.4945 ± 0.0041` vs. `PureLegNet_probe +0.4925`) and `N = 250` (`+0.5147 ± 0.0093` vs. `PureLegNet_probe +0.5081`, `+0.0180` over prior `CondStatMech_48`), jumped `+0.0276 R²` at `N = 1000` (`+0.5393`, within `0.0036` of full fine-tuning `+0.5429` with a completely frozen trunk), and set new overall champions on `HepG2` (`+0.6149`), `K562` (`+0.6646` single), and `Δ(K562-HepG2)` (`r = +0.6724`, `R² = +0.4494`).
- **Remaining frontier:** At `N = 1000`, `combed_ft` (`+0.5386`) did not surpass `mu_only` (`+0.5393`); unfreezing a low-rank LoRA on only the 32 plastic `.admc2` slots (keeping the 160 TFs anchored) with stronger L2 anchoring should beat full FT at `N = 1000` too.

---

## Wall 4 — Autonomous De Novo 3D Helical Pose Discovery Without Supplied `TFin3D` Priors
- **Goal:** Recover true cross-TF 3D B-DNA steric clash angles (`phi_start`, `phi_span`, `r_min`) purely from sequence-to-expression data without supplied crystal structures.
- **Where I stopped:** On `vep-3d-steric-clutter`, de novo learned 3D models improved VEP clutter (`−41.8%`) and `snv_r`, but cross-TF 3D angle recovery remained weak (`r ≈ 0.07`), whereas `genint-pfmc2-cnn-recovery` recovered poses cleanly (`12.5°` MAE, `AUROC = 0.998`) via explicit 2nd-order spacing–orientation epistasis extraction on an 8-TF synthetic CNN.
- **Clues toward a solution:** Direct gradient descent on continuous 3D pose angles from random init hits local phase-wrapping minima; extracting 2nd-order spacing–orientation interaction profiles first (or initializing from discrete phase bins on 10.5-bp helical period) bypasses the phase-wrapping barrier.
- **Likely unlock:** Two-stage discovery: discrete 10.5-bp phase-bin screening on pairwise motif spacing residuals → continuous differentiable 3D pose refinement.
- **Smallest discriminating experiment:** On the 16-TF `track2_data.py` benchmark (known 3D crystal clash + opposite-groove truth), initialize `Helical3DStericLayer` angles from pairwise spacing-residual Fourier phase at period `10.5` bp and compare `Clash r`, `Opp r`, and angle MAE against random angle init.

---

## Wall 5 (CRACKED in Rigor Audit R2!) — Fiber-seq Locus-vs-VEP Broad-Border Shortcut
- **Resolution (`pilot/rigor-audit-3seed-vep-scaling`, `fiberseq_3seed_rigor_audit_gpu_game.py`):** Adding **modality dropout (`p_drop_border = 0.5`)** on the broad 80–160 bp `b_even` border tracks during training completely broke the locus-vs-VEP trade-off across 3 independent seeds (`17, 18, 19`):
  - **Locus improved EVEN FURTHER:** single-seed `BCE = 0.33664 ± 0.00054`, `bp_r = 0.7222 ± 0.0029`, `acc50 = 0.7120 ± 0.0058`; 3-seed homogeneous `BCE = 0.33634`, `bp_r = 0.7245` (`+0.0146` vs. `3× PureCNN`), `acc50 = 0.7146` (`+0.0254`), `SM_AUC = 0.7852`.
  - **1-bp VEP recovered & surpassed `121tf_1kx5`:** single-seed `VEP600 = +0.1594 ± 0.0067` (vs. `121tf` `+0.1525`, `PureCNN` `+0.1363`), 3-seed homogeneous `VEP600 = +0.1620`, `ADASTRA241 = +0.0733 ± 0.0081`, and **powered cross-chromosome `CAGI5(15,341 SNVs, 0 chr20 overlap)`:** `r = +0.0334` vs. `3× PureCNN -0.0115` (**`Δr = +0.0449`, `z = +9.44`, `p = 3.64 × 10⁻²¹`**).
- **Remaining open wall (generalized):** For *EvoFlow* (`fiberseq_collective_evoflow_gpu_game.py`), applying the same `p_drop_border = 0.5` regularization to `b_even` (or orthogonalizing `unmeth_cpg_80` against `gc_local_80`) remains to be tested so EvoFlow's zero-shot `VEP600` (`+0.0731 / str +0.1414` without borders) survives alongside `Boltz m6a_r = -0.7618`.
