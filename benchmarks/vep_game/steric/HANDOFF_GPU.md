# GPU Session Handoff (`agy-gpu` / RTX 3060)

> Continuity brief for resuming the `vep-3d-steric-clutter` / `pfmc2-steric-envelope` research thread directly inside the local `agy-gpu` RTX 3060 container.

## 1. Repository & Branch State (verified clean & pushed)

| Repo | Local path in `agy-gpu` | Active branch | Base / untouched | Key files |
|---|---|---|---|---|
| `jutaipal/self-abstracting-networks` | `/workspace/self-abstracting-networks` | `vep-3d-steric-clutter` | `main` (do not modify unless authorized) | `AGENTS.md`, `benchmarks/vep_game/steric/RESULTS.md`, `benchmarks/vep_game/steric/CROSS_REPO_SYNTHESIS.md`, `benchmarks/vep_game/steric/gpu_full_run.sh` |
| `jutaipal/TFin3D` | `/workspace/TFin3D` | `pfmc2-steric-envelope` | `main` (keep pure NumPy, no PyTorch) | `pfmc2/admc2.py`, `pfmc2/selex_to_admc2.py`, `pfmc2/test_admc2.py` |
| Provenance log | `origin/prompts` (`self-abstracting-networks`) | `prompts` | — | `prompts/2026-12-24-vep-3d-steric-clutter/prompts.json` |

## 2. Where the Research Stands (Completed on Cloud CPU)

Read `benchmarks/vep_game/steric/CROSS_REPO_SYNTHESIS.md` and `benchmarks/vep_game/steric/RESULTS.md` (Sections 1–8) for full tables and negative findings. Summary:

1. **Core hypothesis confirmed across tracks:** Unconstrained short-filter CNNs produce overlapping k-mer soups (~12–16 active filters/bp) whose neutral-SNV clutter cancels by CLT on sequence-level metrics yet degrades 1-bp VEP. Motif-width **3D steric competition** (`MotifOccupancyNet`, `mode='3d_learned'` or `'3d_pfmc2'`, `maxwarm` staging) cuts overlap multiplicity `6–8×`, reduces neutral flank clutter `35–50%`, and improves causal 1-bp `snv_r` `+23–30%` over `short_kmer_cnn`.
2. **Sparse `.admc2` dinucleotides + ProBound NS (`Rube et al. 2022`; `Li et al. 2024`):**
   - **Real human SNVs (ADASTRA BillCipher, 15 TFs / 5,121 SNVs, 40N `PRJEB9797` HT-SELEX):** 40N reads improved `probound_admc2_sparse_Zsnv` by `+5.1` to `+9.9` AUROC pts over 20N; sparse `.admc2` beat mono inside ProBound on **12/15 40N runs (`p = 0.018`)**; CpG-methylated `CEBPB` (`mHT-SELEX`) lifted `motifscan_mono` to `99.0%` `top25` (`direct AUROC 0.9888`) and sparse `.admc2` to `+22.3` direct AUROC pts over mono (`0.624 → 0.847`).
   - **Negative findings preserved:** Uncalibrated C4 `.admc2` log-odds hurt mono (`0.611` vs `0.633`); without register-locking, mono/sparse ProBound drifted on unmethylated `CEBPB_40n` and `FOXA1_40n`.
   - **Sequence-to-expression 1-bp VEP:** Sparse `.admc2` beat CNN (`+27.4%` `snv_r`, `−48.4%` neutral clutter on `ADMC2-3D-VEP`) without overfitting on mono-only `PFMC2-3D-VEP` (where dense ADM inflated clutter `+45.6%`).
3. **Real yeast (`exp_dream_demo_m48`) steric-syntax layer (`run_b2_yeast.py`):**
   - Adding a lightweight RC-symmetric 2nd conv strictly on top of sparse 3D-steric occupancy (`motif_3d_w7_steric_syntax+comp`) closed most of the gap to `short_kmer_cnn` (`seq_r 0.547 vs 0.570`, `ism_r 0.793 vs 0.797`, `top20_flip 0.000`, `7.5×` lower overlap multiplicity) and hit new highs on `feature_kept_dream_m48` (`seq_r 0.6045`, `snv_r 0.6652`).

## 3. Hardware & Environment in `agy-gpu`

- **GPU:** NVIDIA GeForce RTX 3060 (12 GB VRAM), driver `580.196.07`, PyTorch `2.8.0+cu128`, CDI mode (`nvidia.com/gpu=all`, immune to `systemctl daemon-reload`).
- **Storage:** `/workspace` and `/tmp` are mounted on `/mnt/4tb` (`~2.6 TB` free). Keep all large datasets, bundles, caches, and logs under `/workspace/` (never host root).
- **CUDA wiring already complete (`940a6ab`):** All runners in `benchmarks/vep_game/steric/` support `--device auto` and OOM-safe `--eval-batch-size 512`, auto-locate `/workspace/TFin3D`, and `gpu_full_run.sh` auto-fetches checksum-verified `jaspar2024.txt`, `demo_train.txt`, and `a_signal.seq`.

## 4. Immediate GPU Priorities (confirm scope with user before long runs)

1. **Full 5-seed RTX 3060 steric suite (`gpu_full_run.sh`):**
   - Pull latest `vep-3d-steric-clutter` and `pfmc2-steric-envelope`.
   - Run `bash benchmarks/vep_game/steric/gpu_full_run.sh` (Track 1 `n_train=4096` 5 seeds 80 ep, Track 1 audit, Track 2 follow-up `M=48` 5 seeds 60 ep, ADMC2+ProBound 2A+2B 5 seeds, B2 yeast 5 seeds).
   - Compare 5-seed GPU results against the 2–3 seed CPU pilots in `RESULTS.md`, update `RESULTS.md`, commit & push.
2. **Next GPU-scale benchmarks (ask user before starting costly runs):**
   - **Capacity-matched `PWM500-VEP` (`M=128–628`, `n_train=16k–64k`):** test whether 3D steric occupancy + sparse `.admc2` scales to hundreds of motifs on both independent and collinear decoy backgrounds.
   - **Official DREAM 2022 (`exp_dream_official`, `6.7M` sequences + measured paired SNVs):** test `motif_3d_w7_steric_syntax+comp` and sparse `.admc2` on real measured 1-bp yeast SNVs (vs. random-promoter ISM).
   - **Quantitative human Sahu (`exp_sahu_quantitative`, Zenodo 5101420 / GEO GSE180158)** and **register-guarded 100+ TF ADASTRA 40N** scale-up (adding L2 anchor / register lock to prevent ProBound drift on `CEBPB_40n` / `FOXA1_40n`).

## 5. Standing Rules (`AGENTS.md`)

- Never modify `main` unless explicitly authorized; never alter lines 1–5 of `self-abstracting-networks/README.md`.
- Keep `TFin3D` strictly pure NumPy (no PyTorch).
- Record all research-relevant verbatim user prompts on `origin/prompts` (via temporary worktree on `origin/prompts`) linked to branch & commit hashes.
- Preserve negative findings, report sample efficiency / runtime / memory separately, and verify `test_steric.py` / `TFin3D/pfmc2/test_admc2.py` before pushing.
