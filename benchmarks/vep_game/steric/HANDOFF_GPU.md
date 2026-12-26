# GPU Session Handoff (`agy-gpu` / RTX 3060)

> Continuity brief for resuming the `vep-3d-steric-clutter` / `pfmc2-steric-envelope` research thread directly inside the local `agy-gpu` RTX 3060 container.

## 1. Repository & Branch State (verified clean & pushed)

| Repo | Local path in `agy-gpu` | Active branch | Base / untouched | Key files |
|---|---|---|---|---|
| `jutaipal/self-abstracting-networks` | `/workspace/self-abstracting-networks` | `vep-3d-steric-clutter` | `main` (do not modify unless authorized) | `AGENTS.md`, `benchmarks/vep_game/steric/RESULTS.md`, `benchmarks/vep_game/steric/CROSS_REPO_SYNTHESIS.md`, `benchmarks/vep_game/steric/gpu_full_run.sh` |
| `jutaipal/TFin3D` | `/workspace/TFin3D` | `pfmc2-steric-envelope` | `main` (keep pure NumPy, no PyTorch) | `pfmc2/admc2.py`, `pfmc2/selex_to_admc2.py`, `pfmc2/test_admc2.py` |
| Provenance log | `origin/prompts` (`self-abstracting-networks`) | `prompts` | — | `prompts/2026-12-24-vep-3d-steric-clutter/prompts.json` |

## 2. Where the Research Stands (Completed & Cross-Hardware Verified on RTX 3060 GPU + Cloud CPU)

Read `benchmarks/vep_game/steric/CROSS_REPO_SYNTHESIS.md` and `benchmarks/vep_game/steric/RESULTS.md` (Sections 1–10) for full tables and negative findings. Summary:

1. **Full 5-seed `gpu_full_run.sh` suite (Stages 1–6) COMPLETED & VERIFIED ON BOTH RTX 3060 GPU (`d99593e`, `gpu_5seed/`) AND CLOUD CPU (`RESULTS.md` §9):**
   - **Track 1 (`n_train = 4,096`, `80` ep, 5 seeds):** De novo `san_net_matrix_3d_maxwarm` reached **`snv_r = 0.9358–0.9387`** (`+25.6–25.8%` vs. `short_kmer_cnn 0.744–0.747`), `rare_strong_spec95 = 0.991–1.000`, `all_causal_spec95 = 0.933–0.934`, `−60–68%` clash clutter (`0.071` vs. `0.200–0.225`, `clt 1.00–1.05` vs. `3.28–3.63`), `12–13/16` motifs `≥ 0.75`, and `corr_3d_clash = +0.155–0.194`.
   - **Track 2 (`M = 48`, `60` ep, 5 seeds):** `motif_3d_learned_maxwarm` on `pwm500_vep_collin_m48` achieved hardware-invariant `snv_r = 0.616–0.617` with `−38–59%` lower flank clutter (`2.92–2.96` vs. CNN `4.69–7.20`); `motif_3d_steric_syntax+comp` hit `0.604–0.620 / 0.686–0.696` on `feature_kept_dream_m48`; `motif_3d_admc2_probound+comp` hit `0.438–0.440 / 0.597–0.600` on `feature_kept_sahu_m48`; `motif_3d_w7_steric_syntax+comp` hit **`top20_flip = 0.000`** across all 5 seeds on real yeast `exp_dream_demo_m48` (`ism_r = 0.737` vs. CNN `0.721` on GPU; `10.8×` lower overlap multiplicity `2.52`).
   - **Sparse `.admc2` overfitting control (5 seeds):** Beat CNN on `ADMC2-3D-VEP` (`0.788–0.789` vs. `0.627–0.634`, `−39–40%` clutter) while curbing dense ADM clutter inflation (`+18.4%` on `ADMC2`, `+17–25%` on mono-only `PFMC2`).
2. **Fixed pure-NumPy `TFin3D` ProBound (`b496bf7`) + 35-TF / 11,568-SNV Real Human 40N ADASTRA Scale-Up COMPLETED (`RESULTS.md` §10):**
   - Fixed zero-mean gauge `log_ns` clip bug + `eta_free0` centering + overflow-free log-sum-exp, added 5'/3' neutral overhang padding (`flank_pad`), and added pure-*in vitro* homopolymer filtering/guard (`20/20` unit tests pass, zero PyTorch).
   - **35 unmethylated 40N human TFs (`11,568` diploid SNVs, 12 DBD families, zero-shot):** `probound_admc2_sparse_Zsnv` beat `probound_mono_Zsnv` on **21/30 active-step TFs (`sign p = 0.0428`, `Wilcoxon p = 0.00073`)**, beat `motifscan_mono_Zsnv` by `+2.43` AUROC pts (`Wilcoxon p = 0.0174`) at `9×` lower fit time (`5.9s vs. 52.6s`), and on matched 33 TFs `probound_dense_adm_Zsnv` (`0.6093 / rho 0.1863 / top25 68.6%`) matched ChIP-trained `HOCOMOCO v11` (`0.6157 / 0.1844 / 68.2%`, `17/33` wins, `p = 0.879`) and beat HOCOMOCO across all 3 metrics on the 31 canonical-seed TFs.
   - **Remaining SELEX bottlenecks identified:** Unguided `autoseed` palindromic `CGCG...CGCG` artifacts (`CDX2`, `JUND`, `MEF2B`) and *in vitro* homodimer vs. *in vivo* heterodimer/half-site mismatch (`JUN`, `ESR1`, `RARA`).

## 3. Hardware & Environment in `agy-gpu`

- **GPU:** NVIDIA GeForce RTX 3060 (12 GB VRAM), driver `580.196.07`, PyTorch `2.8.0+cu128`, CDI mode (`nvidia.com/gpu=all`, immune to `systemctl daemon-reload`).
- **Storage:** `/workspace` and `/tmp` are mounted on `/mnt/4tb` (`~2.6 TB` free). Keep all large datasets, bundles, caches, and logs under `/workspace/` (never host root).
- **CUDA wiring already complete (`940a6ab`):** All runners in `benchmarks/vep_game/steric/` support `--device auto`, `--resume` / chunking, and OOM-safe `--eval-batch-size 512`, auto-locate `/workspace/TFin3D`, and `gpu_full_run.sh` auto-fetches checksum-verified `jaspar2024.txt`, `demo_train.txt`, and `a_signal.seq`.

## 4. Immediate GPU-Only Priorities (confirm scope with user before long runs)

- *(Completed & cross-verified on RTX 3060 GPU `d99593e` + Cloud CPU)* `gpu_full_run.sh` full 5-seed suite (Stages 1–6) and fixed-ProBound 35-TF ADASTRA 40N scale-up.
- **Next GPU-scale benchmarks (ask user before starting costly runs):**
  1. **Capacity-matched `PWM500-VEP` (`M = 128–628`, `n_train = 16k–64k`, 5 seeds):** test whether 3D steric occupancy + sparse `.admc2` scales to hundreds of motifs on independent and collinear decoy backgrounds.
  2. **Official DREAM 2022 (`exp_dream_official`, `6.7M` sequences + measured paired SNVs):** test `motif_3d_w7_steric_syntax+comp` and sparse `.admc2` on real measured 1-bp yeast SNVs (outside the `~1.8k` demo overfitting regime).
  3. **Quantitative human Sahu (`exp_sahu_quantitative`, Zenodo 5101420 / GEO GSE180158)** and **palindromic-CpG-artifact-filtered `autoseed` + full 57-TF `PRJEB9797` + `mHT-SELEX` ADASTRA scale-up** (testing whether rejecting `CGCG...CGCG` artifact seeds recovers `CDX2`, `JUND`, and `MEF2B`).

## 5. Standing Rules (`AGENTS.md`)

- Never modify `main` unless explicitly authorized; never alter lines 1–5 of `self-abstracting-networks/README.md`.
- Keep `TFin3D` strictly pure NumPy (no PyTorch).
- Record all research-relevant verbatim user prompts on `origin/prompts` (via temporary worktree on `origin/prompts`) linked to branch & commit hashes.
- Preserve negative findings, report sample efficiency / runtime / memory separately, and verify `test_steric.py` / `TFin3D/pfmc2/test_admc2.py` before pushing.
