# Cross-Repository Research Synthesis: 3D Steric Overlap, Sparse `.admc2` Dinucleotides, ProBound Free-Energy Calibration, and 1-bp Variant Effect Prediction

**Date:** 2026-12-26  
**Active research branches (all tested, pushed, `main` preserved unchanged):**
1. **`jutaipal/TFin3D` — `pfmc2-steric-envelope`** (`b496bf7`): `PFMC2 v0.4 / .admc2` pure-NumPy format, denoised adjacent-dinucleotide block (`admc2.py`), `.pfm`/`.adm` converters, fixed pure-NumPy ProBound fast-read L-BFGS (`selex_to_admc2.py`: zero-mean gauge `log_ns` fix, shifted log-sum-exp, 5'/3' neutral overhang padding, pure-*in vitro* homopolymer filter/guard), and 3D steric/groove occlusion envelopes (`20/20` pfmc2 tests pass, zero PyTorch).
2. **`jutaipal/self-abstracting-networks` — `genint-pfmc2-cnn-recovery`**: Generative `PFMC2` / `.admc2` simulator + CNN training + ProBound Boltzmann free-energy 2-bp ISM attribution recovery (`−64.3%` dinucleotide FPs, coupled-TF held-out `r = 0.983`).
3. **`jutaipal/self-abstracting-networks` — `vep-3d-steric-clutter`**: Full 5-seed (`80`/`60` ep) 3D steric filter-overlap & clutter benchmark (`PFMC2-3D-VEP`, `ADMC2-3D-VEP`, `PWM500-VEP-collin`, `feature_kept_dream/sahu`, real yeast `exp_dream_demo`), sparse `.admc2` + ProBound `alpha_NS` + RC-invariant 2nd steric-syntax layers in `MotifOccupancyNet`, and zero-shot 40N HT-SELEX → real human ADASTRA BillCipher ASB VEP across **35 diverse human TFs / 11,568 diploid SNVs** (`test_steric.py` 5/5 pass).

---

## 1. What Demonstrably Improved 1-bp Variant Effect Prediction (VEP)

| Track / Benchmark (Full 5-Seed / 35-TF Verified) | Best Biophysical Model | Baseline | Measured VEP Improvement |
|---|---|---|---|
| **Controlled 3D steric (`PFMC2-3D-VEP`, `n=4,096`, `80` ep, 5 seeds)** | `san_net_matrix_3d_maxwarm` (`1,684` params) | `short_kmer_cnn` (`12,964` params, `snv_r 0.747`, `clash 0.225`) | `snv_r` **+25.6%** (`0.939`), `rare_spec95 = 0.991` (vs. `0.709`), clash clutter **−68.2%** (`0.072`, `1.01×` dist), `clt 3.63 → 1.05`, `12/16` motifs `≥ 0.75` (`4×` unconstrained), de novo 3D clash `r = +0.194` |
| **Collinear GC-confounded decoys (`pwm500_vep_collin_m48`, `60` ep, 5 seeds)** | `motif_3d_learned_maxwarm` (`3,752` params) | `short_kmer_cnn` (`snv_r 0.561` CPU / `0.680` GPU; `flk 4.69–7.20`, `clt 5.59–8.25`) | Hardware-invariant `snv_r = 0.616–0.617` with **`−38%` to `−59%` lower flank clutter** (`2.92–2.96`) and **`2.4–3.6×` lower `clt`** (`2.32–2.34`); `san_net_matrix_3d_maxwarm` hits `flk 2.08–2.13 ≤ dst` (`clt 1.79–1.90`) |
| **Coupled dinuc + 3D steric (`ADMC2-3D-VEP`, `60` ep, 5 seeds)** | `motif_3d_admc2_sparse` (`5.8–5.9%` active) | `short_kmer_cnn` (`snv_r 0.627–0.634`, `neut 0.092–0.095`) | `snv_r` **+24.5–25.6%** (`0.788–0.789`), neutral clutter **−38.9–40.4%** (`0.056–0.057`), while dense ADM inflated clutter `+18.4%` (`+17–25%` on mono-only `PFMC2`) |
| **Exact-word real yeast & human backgrounds (`feature_kept_dream/sahu_m48`, `60` ep, 5 seeds)** | `motif_3d_steric_syntax+comp` (DREAM) & `motif_3d_admc2_probound+comp` (Sahu) | `short_kmer_cnn` (`DREAM 0.547–0.615`, `Sahu 0.414–0.457`) | `snv_r` **`0.686–0.696`** on DREAM (`+13–25%`), **`0.597–0.600`** on Sahu (`+31–44%`), **`7–15×` lower overlap multiplicity** |
| **Real yeast promoters (`exp_dream_demo_m48`, 512 real ISM SNVs, `60` ep, 5 seeds)** | `motif_3d_w7_steric_syntax+comp` | `short_kmer_cnn` (`0.569–0.570`, `ism_r 0.721–0.756`, `top20_flip 0.029–0.049`, `mult 27.2–27.4`) | `seq_r` **0.538–0.540**, `ism_r` **0.725–0.737** (surpassing CNN on GPU!), **`top20_flip = 0.000`** across all 5 seeds on both GPU & CPU, **`10.8×` lower overlap multiplicity** (`2.52`) |
| **CNN attribution → `.admc2` recovery (`genint-pfmc2-cnn-recovery`)** | ProBound Boltzmann free-energy 2-bp ISM | Raw occupancy 2-bp ISM | Saturation FPs **−64.3%** (`14/73 → 5/73`), coupled-TF held-out mutant `r`: **`0.939 → 0.983`** (`−71.7%` error), zero extra forward passes |
| **Real human ChIP-seq ASB SNVs (ADASTRA BillCipher, 35 40N TFs / 11,568 diploid SNVs, 12 DBD families, zero-shot from `PRJEB9797` HT-SELEX)** | Fixed `TFin3D` `probound_admc2_sparse_Zsnv` (`5.9s`) & `probound_dense_adm_Zsnv` (`8.9s`) | `motifscan_mono_Zsnv` (`52.6s`) / `probound_mono_Zsnv` / ChIP-trained `HOCOMOCO v11` | **Sparse `.admc2` beat mono inside ProBound on 21/30 active-step TFs (`sign p = 0.0428`, `Wilcoxon p = 0.00073`, `+0.0137` AUROC)**; beat `motifscan_mono_Zsnv` by **`+2.43`–`+3.11` AUROC pts** (`Wilcoxon p = 0.0174 / 0.0030`) at `6–9×` lower compute; on matched 33 TFs (`10,935` SNVs), `probound_dense_adm_Zsnv` (`0.609 / rho 0.186 / top25 68.6%`) **matched ChIP-trained `HOCOMOCO v11`** (`0.616 / 0.184 / 68.2%`, `17/33` wins, `p = 0.879`) and beat HOCOMOCO on all 3 metrics across the 31 canonical-seed TFs; methylated `CEBPB_40n_meth` reached **`0.775` (`dir AUROC 0.965`)** |

---

## 2. Honest Negative Findings & Boundaries (Preserved Across Branches)

1. **Dense unregularized dinucleotides overfit neutral-SNV clutter in multi-motif predictors:** Across 5 seeds (`60` ep), dense ADM inflated neutral clutter **+24.7%** on mono-only `PFMC2-3D-VEP` (`0.0781 → 0.0974`), **+18.4%** on `ADMC2-3D-VEP` (`0.0564 → 0.0668`), and collapsed on independent HT-SELEX replicate `ELK1_repB` (`0.907 → 0.731`). Sparse gating (`.admc2`) prevented this overfitting in all three settings. Conversely, on deep single-TF 40N HT-SELEX (`N = 30` active-step TFs), L2-regularized `probound_dense_adm_Zsnv` slightly edged sparse `.admc2` (`Δ = −0.0045`, non-significant `p = 0.0795`) at `1.5×` longer fit time.
2. **Naive uncalibrated Cycle-4 dinucleotide log-odds hurt genomic `Z_snv`:** Across all 35 40N TFs, `motifscan_admc2_Zsnv` (`0.5706`) underperformed `motifscan_mono_Zsnv` (`0.5816`), confirming dinucleotide residuals must be jointly calibrated in free-energy space (ProBound L-BFGS or neural backprop).
3. **In vitro → in vivo biological & seeding mismatches (35-TF ADASTRA audit):**
   - **Unguided `autoseed` CpG-palindrome SELEX artifacts:** Even after fixing ProBound drift completely (`b496bf7`), unguided `motifscan` `autoseed` latched onto `CGCG...CGCG` palindromic SELEX barcode/background artifacts on `CDX2_40n` (`CGCGGACTACGCG`, `0.422` vs. HOCOMOCO `0.814`), `JUND_40n` (`GCGTACCGTACGC`, `0.498` vs. `0.705`, partially rescued by ProBound to `0.635`), and `MEF2B_40n`.
   - **Homodimer vs. heterodimer / half-site mismatch:** Single-TF *in vitro* SELEX enriches homodimers that differ from dominant *in vivo* complexes (`JUN_40n` CRE `ATGACGTCAT` vs. AP-1 TRE `TGACTCA`; `ESR1_40n` full ERE palindrome; `RARA_40n` DR0 vs. DR5).
   - **CpG methylation (`CEBPB`):** Unmethylated HT-SELEX misses CpG-methylation specificity, whereas `mHT-SELEX` lifted `CEBPB` to `0.775` (`direct AUROC 0.965`, `motifscan_mono_Zsnv 0.814 / 99.0% top25`).
4. **Low-N noisy experimental overfitting & non-causal `+comp` confounding:** Wide `W=11, M=48` `.admc2` (`10.6k` params) still overfits `~1.8k` noisy yeast promoters (`seq_r 0.419` across 5 seeds; two-stage training mitigates to `0.471`). Adding explicit `+comp` under non-causal GC confounding (`pwm500_vep_collin_m48`) hurt `snv_r` (`0.616 → 0.561`). Dense 2nd syntax convs slightly over-parameterize single-layer `PFMC2-3D-VEP` (`snv_r 0.927 → 0.906`, `neut 0.078 → 0.099`).

---

## 3. Citations

- **ProBound:** Rube, H. T., Rastogi, C., Feng, S., Kribelbauer, J. F., Li, A., Becerra, B., Melo, L. A. N., Do, B. V., Li, X., Adam, H. H., Shah, N. H., Mann, R. S., & Bussemaker, H. J. (2022). Prediction of protein–ligand binding affinity from sequencing data with interpretable machine learning. *Nature Biotechnology*, 40(10), 1520–1527. DOI: `10.1038/s41587-022-01307-0`.
- **PyProBound:** Li, A., Melo, L. A. N., & Bussemaker, H. J. (2024). PyProBound: a modular Python framework for biophysical modeling of protein–DNA interactions from sequencing data. *Genome Biology*, 25(1), 284. DOI: `10.1186/s13059-024-03424-2`.
- **ADASTRA (BillCipher):** Abramov, S., Boytsov, A., Bykova, D., Penzar, D. D., Yevshin, I., Kolmykov, S. K., Fridman, M. V., Favorov, A. V., Vorontsov, I. E., Baulin, E., Kolpakov, F., Makeev, V. J., & Kulakovskiy, I. V. (2021). Landscape of allele-specific transcription factor binding in the human genome. *Nature Communications*, 12, 2751. DOI: `10.1038/s41467-021-23007-0`.
- **HT-SELEX & Methyl-SELEX:** Jolma, A., et al. (2013). DNA-binding specificities of human transcription factors. *Cell*, 152(1–2), 327–339 (ENA `PRJEB3289`); Yin, Y., et al. (2017). Impact of cytosine methylation on DNA binding specificities of human transcription factors. *Science*, 356(6337), eaaj2239 (ENA `PRJEB9797`).
- **GAME:** de Boer Lab, Genomic API for Model Evaluation (`https://github.com/de-Boer-Lab/Genomic-API-for-Model-Evaluation`).

---

## 4. Next Phase (True GPU-Scale Experiments Only)

All 5-seed `gpu_full_run.sh` benchmarks (Stages 1–6) and the fixed-ProBound 35-TF / 11,568-SNV ADASTRA scale-up are now **completed and verified**. Remaining experiments genuinely require GPU throughput or further SELEX seeding upgrades:
1. **Capacity-matched `PWM500-VEP`** (`M = 128–628`, `n_train = 16k–64k`, 5 seeds) on RTX 3060 / GPU: test whether 3D steric occupancy + sparse `.admc2` scales to hundreds of motifs on independent and collinear decoy backgrounds.
2. **Official DREAM 2022 full yeast dataset & measured paired SNVs (`exp_dream_official`, `6.7M` promoters)** — test `motif_3d_w7_steric_syntax+comp` and `motif_3d_admc2_sparse` outside the `~1.8k` demo overfitting regime on real measured 1-bp yeast SNVs.
3. **Quantitative human Sahu enhancer activity (`Zenodo 5101420` / `GEO GSE180158`)** and **palindromic-CpG-artifact-filtered `autoseed` + full 57-TF `PRJEB9797` + `mHT-SELEX` ADASTRA scale-up** (testing whether rejecting `CGCG...CGCG` artifact seeds recovers `CDX2`, `JUND`, and `MEF2B` cleanly without external priors).

