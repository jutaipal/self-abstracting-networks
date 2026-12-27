# BiophysStatMechAdapter v3 (`160`-TF Tier 1–4 + `1KX5` + `.admc2` + Stem-Only Cycle-0 Null Silence) — Practice #2, #3, and #5 (Kircher 2019 SNV VEP) GPU Results

**Branches:**
- `jutaipal/TFin3D`: `pilot/atlas-v03-160tf-1kx5` (`atlas_v03_compact_160tf.json`, `nucleosome_160tf_clash_atlas.{tsv,json}`)
- `jutaipal/self-abstracting-networks`: `pilot/adapter-v3-160tf-snv-vep`
**Hardware:** NVIDIA GeForce RTX 3060 (12 GiB VRAM, CUDA 13.0, AMP)
**Date:** 2026-12-27

---

## 1. Summary of Upgrades

1. **Human Atlas Upgrade (`121` -> `160` unique human TFs, Tiers 1–4):**
   - Added **23 Boltz-2 Tier-4 C2H2 zinc fingers** passing all 4 structural + shuffled-DNA control gates (`ZNF787`, `ZNF713`, `ZSCAN9`, `ZSCAN5A`, `ZNF143`, `GLI2`, `ZBTB18`, `ZBTB7A`, `SCRT1`, etc.) plus erythroid master regulators **`GATA1`** (Tier 2, `3VD6`/`3VEK`) and **`TAL1`** (Tier 1, `2YPA`/`2YPB`).
   - Computed exact PDB `1KX5` C=10 3D nucleosome clash profiles across all `201` motifs / `160` unique TFs (`nucleosome_160tf_clash_atlas.tsv`): all 12 highest-clash DNA wrappers are newly added Tier-4 C2H2 ZFs (`span = 316°–350°`, `min_core = 0.400–0.435`).
2. **ProBound / ENA `.admc2` Dinucleotide Couplings + `DirectBiophysicalSkip`:**
   - Added sparse 4-channel denoised SELEX `.admc2` double-centered PMI residuals (`SPI1`, `ELK1`, `MAX`, `SRF`) with exact RC invariance (`rc_err = 3.81e-06`) plus learnable double-centered L1-gated `StrandEquivariantADMC2Stem` on de novo motifs.
   - Added unnormalized `DirectBiophysicalSkip` (`occ_sum`, ProBound floor `log(alpha_ns + occ_sum)`, `1KX5` clash/pioneer/peel summaries, `log_z`, `x_bio`) bypassing LayerNorm washout.
3. **Watchlist Regularizer Discovery — Stem-Only Cycle-0 Null Silence (`0.02 * F.relu(s_null)^2`):**
   - Penalizing spurious de novo motif stem activations on composition-preserving 4-bp block-shuffled null DNA (without distorting global regression variance via `p_null.var()`) simultaneously healed locus overfitting, set new single-model lentiMPRA records, boosted GM12878 Fiber-seq strong het-SNP VEP by `+37.3%`, boosted Kircher 2019 HepG2 SNV VEP by `+0.0498 r` (`3/3` seeds), and cut neutral flank clutter on both HepG2 (`-8.1%`, `3/3` seeds) and K562 (`-4.6%`).

---

## 2. Practice #3 — GM12878 `chr20` 20× Fiber-seq (`c=96, b=4, 12 ep, seed=17`)

Source JSON: [fiberseq_gm12878_ddg_160tf_admc2_gpu_game.json](fiberseq_gm12878_ddg_160tf_admc2_gpu_game.json)

| Model | Params | `m6A bp_r` | `acc50_r` | **GM12878 het-SNP VEP `all_r`** | **Strong het-SNP `strong_r`** | **Single-Mol AUROC** | **ADASTRA `chr20` `all_r`** | **GAME diff** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fiberseq_pure_cnn_c96` (flagship ref) | 250,466 | 0.70540 | 0.68168 | +0.13244 | +0.17599 | 0.78278 | +0.02087 | — |
| `fiberseq_ddg_121tf_1kx5_c96` (flagship champ) | 281,913 | **0.71751** | 0.70308 | +0.14716 | +0.21903 | 0.78435 | **+0.08223** | `0.00e+00` |
| `fiberseq_ddg_160tf_admc2_c96` (no Cycle-0) | 290,751 | 0.70753 | 0.68962 | +0.16476 | +0.29871 | 0.78424 | +0.02747 | — |
| **`fiberseq_ddg_160tf_admc2_cycle0_c96`** | 290,751 | 0.71734 | **0.70580** | **+0.16705** | **+0.30062** | **0.78438** | +0.08138 | **`0.00e+00`** |

- Newly added Tier-4 Boltz-2 C2H2 ZFs ranked among the top learned GM12878 chemical potentials (`ZNF787` **#1** at `μ = +1.307`, `GLI2` `#6`, `ZSCAN5A` `#11`, `ZNF771` `#15` alongside `CTCF` `#10`).

---

## 3. Practice #2 — Full 3-Cell-Line Human lentiMPRA (`c=128, b=4, 12 ep, seed=42`, official fold 10)

Source JSONs: [human_160tf_admc2_mpra_vep_gpu_game.json](human_160tf_admc2_mpra_vep_gpu_game.json), [human_160tf_cycle0_stem_ablation_gpu_game.json](human_160tf_cycle0_stem_ablation_gpu_game.json)

| Cell | Locked `flagship` Pure (`R²` / `r` / `ρ`) | Locked `flagship` Hybrid (`R²` / `r` / `ρ`) | **NEW `160tf_cycle0_stem` Single (`R²` / `r` / `ρ`)** | **NEW `hybrid_stacked` (`R²` / `r` / `ρ`)** |
|---|---|---|---|---|
| **WTC11** | `0.54949 / 0.74247 / 0.63654` | `0.57694 / 0.76023 / 0.66166` | `0.55512 / 0.74825 / 0.65505` *(full Cycle-0)* | **`0.58238 / 0.76452 / 0.67929`** |
| **HepG2** | `0.58458 / 0.76569 / 0.75330` | `0.60065 / 0.77732 / 0.76706` | **`0.59228 / 0.77330 / 0.76413`** | **`0.61466 / 0.78461 / 0.77474`** |
| **K562** | `0.64841 / 0.80618 / 0.74669` | `0.66551 / 0.81769 / 0.76207` | **`0.65537 / 0.81153 / 0.75701`** | **`0.67070 / 0.81925 / 0.76557`** |

- **GAME Native == Local HTTP Equivalence:** verified on `HepG2/160tf` across 32 Agarwal fold-10 sequences + 16 Kircher 2019 `SORT1` ref/alt SNV pairs (`max_abs_diff = 0.00e+00`).

---

## 4. Practice #5 — Zero-Shot Real Measured Human 1-bp SNV MPRA VEP (Kircher et al. 2019 / CAGI5)

Dataset: `15,091` high-SNR GRCh38 1-bp SNVs (`barcodes >= 10`, indels excluded, `25` Agarwal-overlapping windows filtered out -> **strictly zero canonical overlap** with training sets) across 12 human disease-associated regulatory elements:
- **HepG2 exact cell match (`7,985` SNVs):** `F9`, `LDLR`, `LDLR.2`, `SORT1`, `SORT1.2`, `SORT1-flip` (replicate ceilings: `LDLR r=0.9725`, `SORT1 r=0.9617`, `SORT1-flip r=0.9424`).
- **K562 exact cell match (`2,748` SNVs) + Erythroid HEL 92.1.7 (`4,333` SNVs):** `PKLR-24h`, `PKLR-48h` (replicate ceiling `r=0.8819`), `BCL11A`, `GP1BA`, `HBB`, `HBG1`.

### 4A. Seed-42 Full Ablation (`pure` vs `121tf` vs `160tf` vs `160tf_cycle0` vs `160tf_cycle0_stem` vs `160tf_sleep`)

| Cell | Arm | lentiMPRA `R²` | Kircher `mean_el_r` | Kircher `exact_pooled_r` | High-Effect Sign Acc | Flank Clutter Ratio (↓) |
|---|---|---:|---:|---:|---:|---:|
| **HepG2** | `pure` (`HumanLegNet`) | 0.58458 | +0.4650 | +0.3900 | 0.8004 | 0.5050 |
| | `121tf` (legacy mono-PWM) | 0.58054 | +0.4444 | +0.3854 | 0.8127 | 0.5241 |
| | `160tf` (Tier 1–4 + `.admc2`) | 0.58620 | +0.4696 | +0.4130 | 0.7954 | 0.5388 |
| | `160tf_sleep` (Sleep Physarum) | 0.58193 | +0.4748 | +0.4109 | 0.8091 | 0.5246 |
| | `160tf_cycle0` (`p_null.var()` + stem) | 0.46400 *(slope collapse)* | **+0.4904** | +0.4436 | 0.7983 | 0.5109 |
| | **`160tf_cycle0_stem` (stem-only)** | **0.59228** | +0.4859 | **+0.4453** | **0.8178** | **0.4853** |
| **K562** | `pure` (`HumanLegNet`) | 0.64841 | +0.4887 | +0.5538 | 0.8778 | 0.3494 |
| | `121tf` (missing `GATA1`/`TAL1`) | 0.65505 | +0.4600 | +0.5300 | 0.8362 | 0.3576 |
| | `160tf` (+`GATA1`/`TAL1`+23 ZFs) | 0.65500 | **+0.4948** | **+0.5665** | **0.8900** | 0.3695 |
| | `160tf_sleep` (Sleep Physarum) | 0.65014 | +0.4738 | +0.5036 | 0.8533 | 0.4067 |
| | `160tf_cycle0` (`p_null.var()` + stem) | 0.56835 *(slope collapse)* | +0.4841 | +0.5501 | 0.8557 | **0.2967** |
| | **`160tf_cycle0_stem` (stem-only)** | **0.65537** | +0.4815 | +0.5661 | 0.8610 | 0.3361 |

### 4B. 3-Seed Paired Statistical Confirmation (`seeds 42, 43, 44`: `pure` vs `160tf_cycle0_stem`)

Source JSONs: [human_160tf_admc2_mpra_vep_gpu_game.json](human_160tf_admc2_mpra_vep_gpu_game.json), [human_160tf_cycle0_stem_ablation_gpu_game.json](human_160tf_cycle0_stem_ablation_gpu_game.json), [human_160tf_cycle0_stem_seeds43_44_gpu_game.json](human_160tf_cycle0_stem_seeds43_44_gpu_game.json)

| Cell | Metric | `pure` (`mean ± std`) | **`160tf_cycle0_stem` (`mean ± std`)** | Paired `Δ` | Seed Wins |
|---|---|---:|---:|---:|---:|
| **HepG2** | lentiMPRA `R²` | `0.58911 ± 0.00329` | **`0.59339 ± 0.00186`** | **`+0.00428`** | 2/3 |
| | lentiMPRA `r` | `0.76889 ± 0.00236` | **`0.77326 ± 0.00295`** | **`+0.00437`** | 2/3 |
| | lentiMPRA `ρ` | `0.75869 ± 0.00386` | **`0.76393 ± 0.00157`** | **`+0.00524`** | **3/3** |
| | **Kircher `mean_el_r`** | `0.45971 ± 0.00416` | **`0.49451 ± 0.02105`** | **`+0.03481`** | **3/3** |
| | **Kircher `exact_pooled_r`** | `0.39623 ± 0.00540` | **`0.44599 ± 0.01193`** | **`+0.04976`** | **3/3** |
| | Kircher `high_sign_acc` | `0.80597 ± 0.00422` | **`0.81227 ± 0.00401`** | **`+0.00630`** | 2/3 |
| | **Kircher `flank_clutter` (↓)** | `0.51120 ± 0.00893` | **`0.46993 ± 0.02940`** | **`-0.04126`** (`-8.1%`) | **3/3** |
| **K562** | **lentiMPRA `R²`** | `0.64793 ± 0.00221` | **`0.65593 ± 0.00101`** | **`+0.00800`** | **3/3** |
| | **lentiMPRA `r`** | `0.80675 ± 0.00061` | **`0.81166 ± 0.00062`** | **`+0.00491`** | **3/3** |
| | **lentiMPRA `ρ`** | `0.74955 ± 0.00202` | **`0.75589 ± 0.00261`** | **`+0.00634`** | **3/3** |
| | Kircher `mean_el_r` | `0.47776 ± 0.00830` | **`0.48268 ± 0.00670`** | **`+0.00492`** | 1/3 |
| | **Kircher `exact_pooled_r`** | `0.53403 ± 0.02085` | **`0.56024 ± 0.01302`** | **`+0.02621`** | 2/3 |
| | Kircher `high_sign_acc` | `0.85983 ± 0.02366` | **`0.87527 ± 0.01037`** | **`+0.01543`** | 2/3 |
| | Kircher `flank_clutter` (↓) | `0.36374 ± 0.01063` | **`0.34698 ± 0.01467`** | **`-0.01676`** (`-4.6%`) | 2/3 |

- Across **all 14 metrics (7 HepG2 + 7 K562)**, `160tf_cycle0_stem` beats matched pure `HumanLegNet` on **14/14 means**.

---

## 5. Honest Negative Findings & Open Walls

1. **Joint 3-cell `Δ(K562 - HepG2)` regression (`+0.5825` vs `flagship` `M=48` `+0.6591`):** documented in 5-field format in `OPEN_WALLS.md`.
2. **`p_null.var()` global variance collapse in naive `160tf_cycle0`:** penalizing `p_null.var()` on shuffled sequences shrank global regression amplitude (`R²` dropped on HepG2/K562 despite boosting SNV correlation); cleanly resolved by stem-only `160tf_cycle0_stem` (`0.02 * F.relu(s_null)^2`).
3. **Post-Wake Sleep Physarum (`160tf_sleep`):** modestly lifted HepG2 Kircher `mean_r` (`+0.4696 -> +0.4748`) and erythroid `HBB`/`HBG1` (`+0.6111` / `+0.7025`), but hurt K562 `PKLR` (`+0.5665 -> +0.5036`) and increased K562 flank clutter (`0.3695 -> 0.4067`), so **stem-only Cycle-0 Null Silence** is the clear preferred Watchlist regularizer for human regulatory SNV VEP.
