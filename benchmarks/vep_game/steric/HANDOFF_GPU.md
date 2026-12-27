# GPU Session Handoff (`agy-gpu` / RTX 3060)

> Continuity brief for resuming the `vep-3d-steric-clutter` / `pfmc2-steric-envelope` research thread directly inside the local `agy-gpu` RTX 3060 container.

## 1. Repository & Branch State (verified clean & pushed)

| Repo | Local path in `agy-gpu` | Active branch | Base / untouched | Key files |
|---|---|---|---|---|
| `jutaipal/self-abstracting-networks` | `/workspace/self-abstracting-networks` | `vep-3d-steric-clutter` | `main` (do not modify unless authorized) | `AGENTS.md`, `benchmarks/vep_game/steric/RESULTS.md`, `benchmarks/vep_game/steric/CROSS_REPO_SYNTHESIS.md`, `benchmarks/vep_game/steric/gpu_full_run.sh` |
| `jutaipal/TFin3D` | `/workspace/TFin3D` | `pfmc2-steric-envelope` | `main` (keep pure NumPy, no PyTorch) | `pfmc2/admc2.py`, `pfmc2/selex_to_admc2.py`, `pfmc2/test_admc2.py` |
| Provenance log | `origin/prompts` (`self-abstracting-networks`) | `prompts` | — | `prompts/2026-12-24-vep-3d-steric-clutter/prompts.json` |

## 2. Where the Research Stands (Completed & Cross-Hardware Verified on RTX 3060 GPU + Cloud CPU)

Read `benchmarks/vep_game/steric/CROSS_REPO_SYNTHESIS.md` and `benchmarks/vep_game/steric/RESULTS.md` (Sections 1–12) for full tables and negative findings. Summary:

1. **Full 5-seed `gpu_full_run.sh` suite (Stages 1–6) + GPU Priority 2A/2B/2C (`5623a63`, `96fd9cb`) COMPLETED & VERIFIED (`RESULTS.md` §9 & §11):**
   - **Track 1–2 (`80`/`60` ep, 5 seeds, GPU + Cloud CPU):** De novo `san_net_matrix_3d_maxwarm` reached `snv_r = 0.9358–0.9387` (`+25.6%` vs. CNN), `−60–68%` clash clutter; sparse `.admc2` beat CNN on `ADMC2-3D-VEP` (`0.788–0.789`) while preventing dense-ADM clutter inflation (`+18.4–24.7%`).
   - **Official DREAM 2022 (`500k`, `39,904` real measured SNVs) & Sahu GP5d STARR-seq (`200k` canonical-hash split):** `motif_3d_w7_admc2_syntax+comp` reached `P_sc 0.4545` / `snv_r 0.5974` (`+0.0316` over CNN `c128`), `motif_3d_admc2_sparse+comp` hit `+37.0%` native-yeast OOD (`0.5779`), and every 3D-steric model beat CNN `c48/c128` on human GP5d STARR-seq (`AUROC 0.5789`, `ism_r 0.9272`, `3.8×` lower top-20% ISM sign flips).
2. **Markov-Guarded Pure-NumPy `TFin3D` (`2bd10b1`) + Complete 57-TF / 13,777-SNV 40N + 28-TF / 7,497-SNV Paired `mHT-SELEX` Real Human ADASTRA Scale-Up COMPLETED (`RESULTS.md` §10 & §12):**
   - Pure *in vitro* `TFin3D` fixes (`21/21` unit tests, zero PyTorch, zero genomic priors): zero-mean `log_ns` + shifted log-sum-exp + `flank_pad` + homopolymer guard (`b496bf7`), plus clonal PCR dedup on `L >= 20`, 1st-order Markov dinucleotide matched-null seed fallback, and shift-aware PFM correlation ProBound drift guard (`2bd10b1`). Recovered `CDX2` (`0.422→0.716`/`0.675`), `ATF7` (`0.517→0.685`/`0.674`), `JUND` (`0.562→0.612`), and `MEF2B` (`0.535→0.548`/`0.566`).
   - **All 57 unmethylated 40N human TFs (`13,777` diploid SNVs, 16 DBD families, zero-shot):** `probound_admc2_sparse_Zsnv` (`0.6168`, `6.1s`, `40.3%` active steps) is #1 overall, beating `probound_mono_Zsnv` (`0.6088`) on **`32/47` active-step TFs (`sign p = 0.0186`, `Wilcoxon p = 0.00374`)** and beating `motifscan_mono_Zsnv` (`0.5944`, `54.7s`) by **`+2.24` AUROC pts (`p = 0.0206`)** at `8.9×` faster speed; on 54 matched TFs, `probound_dense_adm_Zsnv` (`0.6185`, `rho 0.2050 > 0.2028`, `t25c 70.3% > 69.6%`) splits **`27/54` AUROC wins (`p = 0.857`)** with ChIP-trained `HOCOMOCO v11`.
   - **All 28 paired CpG-methylated `mHT-SELEX` TFs (`7,497` paired SNVs, zero-shot):** Independently replicated sparse `.admc2` gain (`18/23` active-step wins, `sign p = 0.0106`, `Wilcoxon p = 0.0274`). Pure *in vitro* CpG retention in `m_cons` (`16` TFs, `+0.0092`) vs. CpG eviction (`12` TFs, `−0.0225`) significantly predicts *in vivo* ASB gain (**Mann-Whitney `p = 0.0270`**), and selecting `mHT-SELEX` iff `m_cons` retains `CG` lifts 28-TF `pbS`/`pbD` (`0.6130`/`0.6138`) **above ChIP `HOCOMOCO v11` (`0.6127`)** (`CEBPB_meth 0.8131 / dirA 0.975`) and 54-TF matched `pbD` to `0.6204 / rho 0.2078` (`28/54` AUROC wins, `p = 0.945`).

## 3. Hardware & Environment in `agy-gpu`

- **GPU:** NVIDIA GeForce RTX 3060 (12 GB VRAM), driver `580.196.07`, PyTorch `2.8.0+cu128`, CDI mode (`nvidia.com/gpu=all`, immune to `systemctl daemon-reload`).
- **Storage:** `/workspace` and `/tmp` are mounted on `/mnt/4tb` (`~2.6 TB` free). Keep all large datasets, bundles, caches, and logs under `/workspace/` (never host root).
- **CUDA wiring already complete (`940a6ab`):** All runners in `benchmarks/vep_game/steric/` support `--device auto`, `--resume` / chunking, and OOM-safe `--eval-batch-size 512`, auto-locate `/workspace/TFin3D`, and `gpu_full_run.sh` auto-fetches checksum-verified `jaspar2024.txt`, `demo_train.txt`, and `a_signal.seq`.

## 4. Immediate GPU-Only Priorities (confirm scope with user before long runs)

- *(Completed & verified)* `gpu_full_run.sh` full 5-seed suite (Stages 1–6), capacity-matched `PWM500-VEP` (`16k`, `M=128–256`), official DREAM 2022 (`50k`/`500k`, `39,904` real measured SNVs), canonical-split Sahu GP5d STARR-seq (`200k`), AND Markov-guarded complete 57-TF unmethylated + 28-TF paired `mHT-SELEX` ADASTRA scale-up.
- **Next GPU-scale benchmarks (ask user before starting costly runs):**
  1. **Full `6.07M` DREAM 2022 training + non-saturating log-linear / softplus high-expression readout** for `motif_3d_admc2_sparse+comp`.
  2. **Human quantitative MPRA (`human_mpra_data.tar.gz`, Zenodo `10633252`) + hybrid *in vitro* `.admc2` initialization:** test whether initializing `MotifOccupancyNet` with our 57+28 pure *in vitro* ProBound `.admc2` kernels improves quantitative human 1-bp SNV delta-expression and sample efficiency over de novo CNNs.
  3. **GAME HTTP interoperability adapter (`AGENTS.md`)** verifying numerical equivalence across native in-process and localhost HTTP modes.

## 5. Standing Rules (`AGENTS.md`)

- Never modify `main` unless explicitly authorized; never alter lines 1–5 of `self-abstracting-networks/README.md`.
- Keep `TFin3D` strictly pure NumPy (no PyTorch).
- Record all research-relevant verbatim user prompts on `origin/prompts` (via temporary worktree on `origin/prompts`) linked to branch & commit hashes.
- Preserve negative findings, report sample efficiency / runtime / memory separately, and verify `test_steric.py` / `TFin3D/pfmc2/test_admc2.py` before pushing.
