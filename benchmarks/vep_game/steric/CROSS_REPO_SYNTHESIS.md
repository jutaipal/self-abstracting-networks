# Cross-Repository Research Synthesis: 3D Steric Overlap, Sparse `.admc2` Dinucleotides, ProBound Free-Energy Calibration, and 1-bp Variant Effect Prediction

**Date:** 2026-12-26  
**Active research branches (all tested, pushed, `main` preserved unchanged):**
1. **`jutaipal/TFin3D` — `pfmc2-steric-envelope`**: `PFMC2 v0.4 / .admc2` pure-NumPy format, denoised adjacent-dinucleotide block (`admc2.py`), `.pfm`/`.adm` converters, fast `motifscan` + opt-in ProBound count-table L-BFGS HT-SELEX pipeline (`selex_to_admc2.py`, canonical-motif & homopolymer guard), and 3D steric/groove occlusion envelopes (`43` tests, `0` failures).
2. **`jutaipal/self-abstracting-networks` — `genint-pfmc2-cnn-recovery`**: Generative `PFMC2` / `.admc2` simulator + CNN training + ProBound Boltzmann free-energy 2-bp ISM attribution recovery (`−64.3%` dinucleotide FPs, coupled-TF held-out `r = 0.983`).
3. **`jutaipal/self-abstracting-networks` — `vep-3d-steric-clutter`**: 3D steric filter-overlap & clutter benchmark (`PFMC2-3D-VEP`, `ADMC2-3D-VEP`, `feature_kept_dream/sahu`, `PWM500-VEP`, real yeast `exp_dream_demo`), sparse `.admc2` + ProBound `alpha_NS` + RC-invariant 2nd steric-syntax layers in `MotifOccupancyNet`, and zero-shot HT-SELEX → real human ADASTRA BillCipher ASB VEP across 15 TFs / 5,121 diploid SNVs (`test_steric.py` 5/5 pass).

---

## 1. What Demonstrably Improved 1-bp Variant Effect Prediction (VEP)

| Track / Benchmark | Best Biophysical Model | Baseline | Measured VEP Improvement |
|---|---|---|---|
| **Controlled 3D steric (`PFMC2-3D-VEP`, Exp 1B)** | `san_net_matrix_3d_maxwarm` & `motif_3d_admc2_sparse` | `short_kmer_cnn` (`snv_r 0.722`, `neut 0.180`) | `snv_r` **+20.6%–22.9%** (`0.871–0.887`), neutral clutter **−41.8% to −47.9%** (`0.105–0.094`), `clt_ratio 2.27 → 1.25–1.49` |
| **Coupled dinuc + 3D steric (`ADMC2-3D-VEP`)** | `motif_3d_admc2_sparse` (`2.4%` steps active) | `short_kmer_cnn` (`snv_r 0.618`, `neut 0.110`) | `snv_r` **+27.4%** (`0.787`), `coupled_r` **+28.8%** (`0.822`), neutral clutter **−48.4%** (`0.057`) |
| **Exact-word real yeast & human backgrounds (`feature_kept_dream/sahu_m48`)** | `motif_3d_admc2_sparse+comp` & `motif_3d_steric_syntax+comp` | `short_kmer_cnn` (`DREAM 0.511`, `Sahu 0.450`) | `snv_r` **+29.9%–30.2%** on DREAM (`0.664–0.665`), **+23.4%** on Sahu (`0.555`), `−14%` clutter, **6–18× lower overlap multiplicity** |
| **Real yeast promoters (`exp_dream_demo_m48`, 512 real 1-bp ISM SNVs)** | `motif_3d_w7_steric_syntax+comp` | `motif_3d_learned+comp` (`0.506 / 0.625`) vs. `short_kmer_cnn` (`0.570 / 0.797`, `mult 12.3`) | `seq_r` **0.547**, `ism_r` **0.793** (matching CNN!), `top20_flip = 0.000`, **7.5× lower overlap multiplicity** (`1.64`) |
| **CNN attribution → `.admc2` recovery (`genint-pfmc2-cnn-recovery`)** | ProBound Boltzmann free-energy 2-bp ISM | Raw occupancy 2-bp ISM | Saturation FPs **−64.3%** (`14/73 → 5/73`), coupled-TF held-out mutant `r`: **`0.939 → 0.983`** (`−71.7%` error), zero extra forward passes |
| **Real human ChIP-seq ASB SNVs (ADASTRA BillCipher, 15 TFs / 5,121 SNVs, zero-shot from 40N HT-SELEX)** | `probound_admc2_sparse_Zsnv`, `probound_dense_adm_Zsnv`, & `motifscan_mono_Zsnv` | 20N SELEX / uncalibrated C4 `Z_snv` / ChIP-trained `HOCOMOCO v11` | **40N vs. 20N** lifted `probound_admc2_sparse_Zsnv` by **+5.1 to +9.9 AUROC pts** (`MAX`, `SRF`, `ELF1`); sparse `.admc2` beat mono inside ProBound on **12/15 40N runs** (`p = 0.018`); methylated 40N `CEBPB` reached **`99.0%` `top25` conc / `direct AUROC 0.989`** (vs. HOCOMOCO `92.0% / 0.856`) |

---

## 2. Honest Negative Findings & Boundaries (Preserved Across Branches)

1. **Dense unregularized dinucleotides overfit neutral-SNV clutter:** On mono-only `PFMC2-3D-VEP`, dense ADM inflated neutral clutter **+45.6%** (`0.096 → 0.140`) and `clt_ratio` **+65.7%**; on `ADMC2-3D-VEP` distant clutter jumped **+44.9%**; on independent HT-SELEX replicate `ELK1_repB`, dense ADM collapsed (`AUROC 0.907 → 0.731`). Sparse gating (`.admc2`) prevented this overfitting in all three settings.
2. **Naive uncalibrated Cycle-4 dinucleotide log-odds hurt genomic `Z_snv`:** Across 14 40N TFs, `motifscan_admc2_Zsnv` (`0.611`) dropped below `motifscan_mono_Zsnv` (`0.633`), showing dinucleotide residuals should be jointly calibrated in free-energy space (ProBound L-BFGS or neural backprop) rather than added uncalibrated.
3. **In vitro → in vivo epigenetic assay mismatch (`CEBPB` CpG methylation):** Unmethylated HT-SELEX dinucleotides degraded *in vivo* `CEBPB` ASB, whereas CpG-methylated `mHT-SELEX` (`PRJEB9797`) turned `probound_admc2_sparse_Zsnv` into a **+22.3 pt** direct-AUROC win over mono (`0.624 → 0.847`) and **+12.8 pt** win over dense ADM.
4. **Low-N noisy experimental overfitting & model-mismatch nonlinearities:** Wide `W=11, M=48` `.admc2` (`10.6k` params) overfit `~1.8k` noisy yeast promoters (`seq_r 0.506 → 0.433`; partially rescued to `0.479` via two-stage training). Wrapping linear occupancy in `log1p(occ / alpha_NS)` degraded linear-occupancy synthetic tasks (`PFMC2`, `ADMC2`). Dense 2nd syntax convs over-parameterized simple single-layer `PFMC2-3D-VEP` (`snv_r 0.873 → 0.836`).
5. **SELEX pipeline pitfalls (now guarded in `TFin3D`):** Unmatched `ZeroCycle` synthesis batches cause composition drift in read-level MLE (always use matched-tube `C1..C4`); `autoseed(..., fast=True)` on 20N reads can select `W=19/20` tandem/flank seeds or poly-G artifacts (now guarded by `select_canonical_selex_motif` in `TFin3D/pfmc2/selex_to_admc2.py`). Without a register-preservation guard, mono/sparse ProBound L-BFGS occasionally drifted off-register (`CEBPB_40n`, `FOXA1_40n`).

---

## 3. Citations

- **ProBound:** Rube, H. T., Rastogi, C., Feng, S., Kribelbauer, J. F., Li, A., Becerra, B., Melo, L. A. N., Do, B. V., Li, X., Adam, H. H., Shah, N. H., Mann, R. S., & Bussemaker, H. J. (2022). Prediction of protein–ligand binding affinity from sequencing data with interpretable machine learning. *Nature Biotechnology*, 40(10), 1520–1527. DOI: `10.1038/s41587-022-01307-0`.
- **PyProBound:** Li, A., Melo, L. A. N., & Bussemaker, H. J. (2024). PyProBound: a modular Python framework for biophysical modeling of protein–DNA interactions from sequencing data. *Genome Biology*, 25(1), 284. DOI: `10.1186/s13059-024-03424-2`.
- **ADASTRA (BillCipher):** Abramov, S., Boytsov, A., Bykova, D., Penzar, D. D., Yevshin, I., Kolmykov, S. K., Fridman, M. V., Favorov, A. V., Vorontsov, I. E., Baulin, E., Kolpakov, F., Makeev, V. J., & Kulakovskiy, I. V. (2021). Landscape of allele-specific transcription factor binding in the human genome. *Nature Communications*, 12, 2751. DOI: `10.1038/s41467-021-23007-0`.
- **HT-SELEX & Methyl-SELEX:** Jolma, A., et al. (2013). DNA-binding specificities of human transcription factors. *Cell*, 152(1–2), 327–339 (ENA `PRJEB3289`); Yin, Y., et al. (2017). Impact of cytosine methylation on DNA binding specificities of human transcription factors. *Science*, 356(6337), eaaj2239 (ENA `PRJEB9797`).
- **GAME:** de Boer Lab, Genomic API for Model Evaluation (`https://github.com/de-Boer-Lab/Genomic-API-for-Model-Evaluation`).

---

## 4. Next Phase (Pending GPU Access)

Once a CUDA GPU environment is attached, run [`gpu_full_run.sh`](gpu_full_run.sh) plus:
1. **Capacity-matched `PWM500-VEP`** (`M = 128–628`, `n_train = 4,096–16,384`, 5 seeds) comparing `short_kmer_cnn`, `motif_3d_admc2_sparse`, `motif_3d_steric_syntax`, and `san_net_matrix_3d`.
2. **Official DREAM 2022 full yeast dataset & measured paired SNVs (`exp_dream_official`)** — testing whether `motif_3d_w7_steric_syntax+comp` and `motif_3d_admc2_sparse` scale cleanly at `n_train ≈ 6.7M` (eliminating the `~1.8k` demo overfitting regime).
3. **Quantitative human Sahu enhancer activity (`Zenodo 5101420` / `GEO GSE180158`)** and **100+ TF ADASTRA BillCipher scale-up** with register-guarded ProBound + `TFin3D` `.admc2` models.
