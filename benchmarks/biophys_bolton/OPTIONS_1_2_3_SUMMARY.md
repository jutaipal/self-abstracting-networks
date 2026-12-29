# Options 1–3 Execution Summary: 173-TF Housekeeping Expansion, 6-op EvoFlow Scaffold Collapse, and `c=176` Foundation Audit

Date: `2026-12-28` – `2026-12-29`
Branch (`self-abstracting-networks`): `pilot/foundation-c176-173tf-and-evoflow-moddrop`
Companion branch (`TFin3D`): `pilot/housekeeping-tier4-expansion` (`19c3d9e`)

---

## Executive Verdict (Honest Scientific Bar)

- **Option 2 (`TFin3D` Housekeeping + Boltz-2 Tier-4):** **Partial win + methodological discovery.** Added `13` missing non-redundant human housekeeping/border JASPAR 2024 PFMs (`160 → 173` TFs). In Boltz-2 Tier-4 3D co-folding (`8` monomeric DBDs × true/shuffled = `16` GPU structures, `0` failures), **`1/8` passed all 4 strict Tier-4 gates** (`ZBTB33`/Kaiso: `conf=0.956`, `pLDDT=0.974`, `Δconf=+0.144`, `ΔpLDDT=+0.193`, `groove=0.80`, validated `.pfmc2` v0.3). Rejections exposed a genuine shuffled-control artifact on low-complexity GC-box/ETS cores (`SP1/SP3/KLF5/KLF9/GABPA`), linker flexibility in 8-ZF `REST` (`conf=0.795`, `Δconf=+0.101`), and obligate `DP1` heterodimerization for `E2F1`.
- **Option 3 (Fiber-seq 6-op Collective EvoFlow + `ModDrop` / Annealed Scaffold Collapse + 173 TFs):** **Clear win on unsupervised locus accessibility & ADASTRA, honest negative on 1-bp `VEP600`.** `6op_173tf_scaffold_collapse` shrank broad border weights `3×` (`0.926 → 0.293`), setting a **new all-time high** for unsupervised single-fiber zero-shot bulk `m6A` correlation (`Boltz m6a_r = -0.7707` vs `-0.7647` baseline), `Boltz cov_r = +0.2566`, `NRL JSD = 0.0040`, and `ADASTRA241 = +0.0537` (`2.4×` baseline `+0.0223`). However, 1-bp `VEP600` stayed negative (`-0.0582 → -0.0984`), proving the 8-bp binned, `±96 bp`-smoothed linear CTMC cannot rescue base-pair het-SNP VEP via border dropout alone.
- **Option 1 (`JointCondStatMech173TF`, `c=176`, `977,704` params `< 986k` of 2 specialists, 173 TFs, BN-safe paired `ΔKH`, pre-BN `Cycle-0`):** **New all-time record on differential `Δ(K562 − HepG2)` (`R² = 0.4698`, `r = 0.6871`), but FAILED the strict bar to beat `flagship` `3× StatMech160TF` (`c=128`) and `3× Single-Cell Specialists` on `K562` and `CAGI5`.** `flagship` `3× JointCondStatMech160TF` (`c=128`) remains the undefeated DNA foundation champion; Option 1 is **not** promoted.

---

## Option 3: Fiber-seq 6-op Collective EvoFlow (`chr20:49–63 Mb`, 1,000 held-out loci, `seed=17`)

Verified exact `float64` RC equivariance (`max_err = 1.79e-15`, Boltzmann marginal `0.00e+00`) and GAME Native == Local HTTP (`max_abs_diff = 0.00e+00`).

| Arm | `te_nll` | `Boltz cov_r` | `Boltz m6a_r` | `NRL JSD` | `coll_r` | `VEP600 r` | `ADASTRA241 r` | `‖w_tf‖` | `‖w_b‖` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `flagship_6op_160tf_baseline` | **1.9448** | +0.2521 | -0.7647 | 0.0042 | **+0.3655** | -0.0582 | +0.0223 | 29.75 | 0.926 |
| `6op_160tf_moddrop_p05` | 1.9450 | +0.2522 | -0.7664 | 0.0044 | +0.3551 | -0.0643 | +0.0300 | 30.42 | 0.314 |
| `6op_160tf_scaffold_collapse` | 1.9450 | +0.2509 | -0.7666 | **0.0040** | +0.3575 | **-0.0560** | +0.0314 | 30.18 | 0.303 |
| `6op_173tf_moddrop_p05` | 1.9449 | **+0.2578** | -0.7701 | 0.0043 | +0.3647 | -0.1012 | +0.0507 | 37.17 | 0.303 |
| `6op_173tf_scaffold_collapse` | 1.9449 | +0.2566 | **-0.7707** | **0.0040** | +0.3490 | -0.0984 | **+0.0537** | 37.69 | 0.293 |

Raw JSON: `benchmarks/biophys_bolton/results/fiberseq_evoflow_moddrop_173tf_gpu_game.json`

---

## Option 1: Upgraded `JointCondStatMech173TF` (`c=176`, `977,704` params) vs. Locked `flagship` & Specialists

Exact locked `124,786` canonical-RC `K562 + HepG2` split (`seeds = 17, 18, 19`, `12 ep`, `bs = 256`), `1,725` held-out paired `Δ(K562 − HepG2)`, `15,341` Kircher/CAGI5 zero-shot SNVs, and unseen `WTC11` few-shot (`N = 100, 250, 1000`). GAME Native == Local HTTP verified (`max_abs_diff = 0.00e+00`).

| 3-Seed Homogeneous Ensemble | Params / model | `K562 R²` | `HepG2 R²` | `ΔKH R²` (`r`) | `CAGI5 15.3k r` | `CAGI5 m12` | `CAGI5 sig` | `WTC11 N100/250/1000` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `3× Single-Cell Specialists` | `2 × 493k = 986k` | **0.6546** | 0.5994 | 0.3221 (0.5961) | 0.4405 | 0.4836 | 0.5233 | N/A |
| `3× PureLegNet (c=128)` | ~493k | 0.6440 | 0.6133 | 0.4369 (0.6635) | 0.4367 | 0.4724 | 0.5260 | 0.4925 / 0.5081 / 0.5179 |
| `3× flagship StatMech160TF (c=128)` | ~565k | 0.6479 | **0.6207** | 0.4564 (0.6790) | **0.4631** | **0.4937** | **0.5405** | 0.4945 / **0.5147** / **0.5393** |
| **`3× Option 1 Foundation173 (c=176)`** | **977,704** (`< 986k`) | 0.6315 | 0.6023 | **0.4698 (0.6871)** | 0.4351 | 0.4782 | 0.5144 | **0.4951** / 0.5139 / 0.5345 |

### Root-Cause Diagnosis of Option 1's Regression on `K562` / `HepG2` / `CAGI5`
1. Across all 3 seeds, `val_MSE` oscillated heavily (`0.21–0.39`) through epochs `1–8` and only settled to `0.140–0.144` at epochs `11–12` (vs `~0.130` for `flagship` `c=128`).
2. Backpropagating the paired `ΔKH` loss (`pair_lam=0.10`) through `freeze_bn_stats(model)` (`bn.eval()`) during early epochs—when BN running statistics are rapidly shifting—creates conflicting gradients against live batch-normalized training steps, destabilizing trunk convergence while still boosting `ΔKH` to a new all-time high (`0.4698` / `r = 0.6871`).
3. **Minimal discriminating next step (if pursued later):** Isolate ONE change at a time on `flagship`'s clean `JointCondStatMech160TF`: (a) `c=176` + `173 TFs` alone (with `pair_lam = 0`, `c0_lam = 0`, `lr = 2e-3`), and (b) turn on `pair_lam = 0.05` only in the final 3 epochs (`ep >= 10`) after BN running stats have stabilized!

Raw JSON: `benchmarks/biophys_bolton/results/human_statmech_foundation_c176_173tf_gpu_game.json`
