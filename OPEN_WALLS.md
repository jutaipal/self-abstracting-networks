# Open Capability Walls & Clues for Future Models (`self-abstracting-networks`)

Per [AGENTS.md](AGENTS.md) (*"Mark where you gave up because it was too hard—and leave clues"*), this file records promising paths that hit a current mathematical, optimization, or engineering wall—explicitly separated from falsified dead ends—so stronger future models do not inherit today's limits as scientific conclusions.

---

## Wall 1 — DREAM 6.7M Native `High`-Expression Tail Regression in `PrixFixeLegNetStatMechV2`
- **Goal:** Match or beat `PrixFixeLegNetPureDirectional` (`High r² = 0.3511`) on the DREAM 2022 private native-`High` yeast promoter subset while keeping `statmech_v2`'s wins on the other 8/9 subsets (`All r² = 0.9055`, `Challenging r² = 0.8454`, `SNVs r² = 0.6616`).
- **Where I stopped:** Verified on `de Boer 2019` (`N = 8,033`) and `Vaishnav 2022` (`N = 2,675`) (`flagship-sleep-pilot: pilot_statmech_hightail_fix_game.py`) that replacing `LayerNorm` with `BatchNorm1d` hurts overall $R^2$ badly (`-1.4` to `-3.8` pts), while keeping `LayerNorm` + adding a zero-init un-normalized magnitude bypass (`mag_bypass`) shaved Top-10% random-promoter `High` MSE on both datasets (`6.257 → 6.183`, `7.138 → 7.121`) without harming overall $R^2$. Did not re-train on the full 6.7M DREAM dataset due to runtime/GPU budget.
- **Clues toward a solution:** `LayerNorm` is an **invariant** when fusing heterogeneous scales (`f_lse`, `occ_sum`, `log_z_norm`, `x_bio`), not a bug to remove; furthermore, `statmech_v2_baseline` already beat `pure_dir` by `-11.7%` MSE on random-DNA Top-10% `High`. The DREAM `High` failure is therefore specific to **native ultra-high yeast promoters** (likely dense cooperative homotypic clusters hitting `ThermodynamicStericLayer`'s hard clamp `E.clamp(-15, 15)` or `occ` hard-core saturation `L/w = 10` rather than `LayerNorm` alone).
- **Likely unlock:** Unclamped / soft-saturated log-partition energy (`logZ`) bypass + per-block residual gating tested directly on native yeast promoters (not random-DNA top decile).
- **Smallest discriminating experiment:** Train `statmech_v2_mag_bypass` vs. `statmech_v2_baseline` for 1 epoch on a 500k stratified DREAM subset and score specifically on the official `High` native promoter subset (`Evaluation.ipynb` indices).

---

## Wall 2 — Bridging Sleep-Reorganization's De Novo Win (`+26.1` pts on `PWM64`) onto Regularized Biophysical Flagship Models
- **Goal:** Transfer the massive de novo gains of Post-Wake Sleep Reorganization (`+26.1` pts `Test R²` and `2.8×` more rare human TFs on `PWM64` `M1 = 256`; `+12.2` pts on `M1 = 64` 16-TF DNA) onto Practical Flagship architectures (`PrixFixeLegNetStatMechV2` / `BiophysStatMechAdapter`) on real measured genomic data.
- **Where I stopped:** On small-$N$ real yeast (`Vaishnav 2022`, $N = 1{,}634$ train), bolting Sleep (`sleep_physarum_drop`) onto `PrixFixeLegNetStatMechV2` gave only `+0.0004` Hybrid $R^2$ (`+0.6610` vs `+0.6606` matched 44-ep, `ColSp = 0.139` vs `0.000`), and widening to `M = 48` hurt (`+0.6505`) because the model already had strong structural regularization (`ThermodynamicStericLayer + LayerNorm + BatchNorm + Dropout`) and tiny $N$.
- **Clues toward a solution:** Sleep Reorganization's gains scale **monotonically with motif diversity $K$ and overparameterization $M_1 / K$**: `+0.0004` at regularized $N=1.6\text{k}$ yeast → `+0.122` at $K=16, M_1=64$ de novo DNA → **`+0.261`** at $K=64, M_1=256$ de novo human TFs! Furthermore, on `PWM64`, unshielded `physarum_drop` over-pruned (`ColSp = 0.643`, wiping out rare TFs to `3.33/16`), whereas **SNR-gated 2-hit shielding (`cos(gA_col, gB_col) > 0.35`) + Small-World Connection Laplacian + Waved Lateral Inhibition** jumped to `Test R² = +0.5122`, `SNV r = +0.5948`, `12.0/16` rare TFs—yet kept `ColSp = 0.004` (high flank clutter `0.260` vs `0.166` unshielded).
- **Likely unlock:** (a) Apply Sleep Reorganization on **large-$N$, high-motif-diversity real human datasets** (`K562 lentiMPRA 78k`, `GM12878 Fiber-seq 25k`) with **Cycle-0 random-DNA variance silence** (PR #6) to eliminate flank clutter without blind weight deletion, and (b) test **converged Wake** (150+ ep) on `PWM64` so Wake symmetry-breaking is separated from post-memorization reorganization.
- **Smallest discriminating experiment:** Run `Cycle-0 random-DNA variance silence` + `Post-Wake SNR-2hit Physarum` on `fiberseq_ddg_121tf_1kx5_c96` (`GM12878 chr20`) and measure zero-shot het-SNP `VEP` and external `ADASTRA` ASB correlation against `flagship` (`VEP = +0.1472`, `ADASTRA = +0.0822`).

---

## Wall 3 — Few-Shot Unseen Cell-Type Transfer (`K562 + HepG2 → WTC11`) When De Novo Motifs Miss Target-Lineage TFs
- **Goal:** Beat both frozen linear probing (`+0.493 / +0.508`) and full fine-tuning (`+0.543` at $N=1000$) on unseen `WTC11` iPSC lentiMPRA by adapting only low-dimensional cell-state chemical potentials $\mu_m(c)$.
- **Where I stopped:** On `flagship` (`human_lentimpra_3cell_gpu_game.py`), adapting scalar $\mu_m(\text{WTC11})$ beat full fine-tuning at $N=100, 250$ (`+0.485 / +0.497` vs `+0.476 / +0.494`) but trailed frozen linear probing and lost at $N=1000$ because de novo motifs trained on `K562 + HepG2` lacked WTC11 pluripotency TFs (`POU5F1/SOX2/NANOG`).
- **Clues toward a solution:** `TFin3D@flagship` (`3e2c286`) already contains 159 human PDB crystal TFs (including pluripotency factors), and switching from saturated sigmoids to **raw unsaturated $\Delta\Delta G$** unlocked a 4× jump on `ADASTRA` in Practice #3 (`Fiber-seq`).
- **Likely unlock:** Pre-loading the full unsaturated 159-TF `TFin3D` $\Delta\Delta G$ bank inside `ConditionalThermodynamicStericLayer` and fitting sparse $\mu_m(\text{WTC11})$ with 2-hit coincidence shielding (so inactive TFs stay at $\mu_m \ll 0$ while active pluripotency TFs turn on from $N=100$ examples).
- **Smallest discriminating experiment:** Compare 159-TF unsaturated $\Delta\Delta G$ `cond_mu(WTC11)` with 2-hit sparse regularization against frozen linear probe and full fine-tuning at $N = 100, 250, 1000$ on the locked `WTC11` fold-10 split.

---

## Wall 4 — Autonomous De Novo 3D Helical Pose Discovery Without Supplied `TFin3D` Priors
- **Goal:** Recover true cross-TF 3D B-DNA steric clash angles (`phi_start`, `phi_span`, `r_min`) purely from sequence-to-expression data without supplied crystal structures.
- **Where I stopped:** On `vep-3d-steric-clutter`, de novo learned 3D models improved VEP clutter (`−41.8%`) and `snv_r`, but cross-TF 3D angle recovery remained weak (`r ≈ 0.07`), whereas `genint-pfmc2-cnn-recovery` recovered poses cleanly (`12.5°` MAE, `AUROC = 0.998`) via explicit 2nd-order spacing–orientation epistasis extraction on an 8-TF synthetic CNN.
- **Clues toward a solution:** Direct gradient descent on continuous 3D pose angles from random init hits local phase-wrapping minima; extracting 2nd-order spacing–orientation interaction profiles first (or initializing from discrete phase bins on 10.5-bp helical period) bypasses the phase-wrapping barrier.
- **Likely unlock:** Two-stage discovery: discrete 10.5-bp phase-bin screening on pairwise motif spacing residuals → continuous differentiable 3D pose refinement.
- **Smallest discriminating experiment:** On the 16-TF `track2_data.py` benchmark (known 3D crystal clash + opposite-groove truth), initialize `Helical3DStericLayer` angles from pairwise spacing-residual Fourier phase at period `10.5` bp and compare `Clash r`, `Opp r`, and angle MAE against random angle init.
