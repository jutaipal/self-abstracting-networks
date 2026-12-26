# Rung 1: $\text{IC}_{50}$ ($M_{50}$) Rare-under-Masking Algorithm Evaluator

**Branch:** `algo-eval-ic50` (branched from `main` at `7817d17c4eb0e2bb57706774417afc214b034a32`)  
**Date:** `2026-12-25`  
**Assistant:** Antigravity *(Model variant / reasoning level: Not reported to agent runtime)*

## Motivation

Single-point hard benchmarks (such as `PWM500 v2` at `M = 628`, where all 6 arms scored `0/192`) suffer from **false negatives**: a 3× improvement in search still scores `0`, leaving no experimental gradient.

This evaluator applies a biological **$\text{IC}_{50}$ dose–response ladder** to learning/search algorithms:
- Hold **6 rare target motifs** (`p_rare = 0.08`, `β = ±2.0`) and **4 null control motifs** (`p_null = 0.10`, `β = 0.0`) fixed in `L = 80` bp DNA (`N_train = 2,400`, `N_val = 500`, `N_test = 500`, `σ = 0.5`).
- Sweep the number of **strong co-active masking motifs** (`p_bg = 0.25`, `β = ±2.5`) across **`M_bg ∈ {0, 4, 16, 48}`**.
- Anchor every single data draw with:
  1. **`oracle_true_pwms`** (known-motif ridge ceiling — respects information theory by proving the signal is genuinely recoverable across the entire ladder), and
  2. **`null_permuted_cnn`** (identical CNN on permuted labels — guarantees the floor is `0.00`).
- Report the log1p-interpolated **$M_{50}$** (the co-active masking count where rare-mechanism recovery crosses **50%**), alongside continuous signed intervention ratio (`pred_delta / true_delta`), oracle-normalized ratio, null-motif RMS, test $R^2$, and CPU wall-clock time.

## Calibrated Rung 1 Results (2 seeds per rung, CPU)

Command:
```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python benchmarks/algo_eval_ic50/eval_ic50.py --seeds 2 --m-bg 0 4 16 48
```

| Method | `M50_rec` (50% recovery) | `M50_ratio` (50% signed effect) | `M_bg = 0` | `M_bg = 4` | `M_bg = 16` | `M_bg = 48` | Typical CPU time / fit |
|---|---:|---:|---:|---:|---:|---:|---:|
| `oracle_true_pwms` | **`>48`** | **`>48`** | `1.00` (`r=0.99`) | `1.00` (`r=1.00`) | `0.92` (`r=0.98`) | `0.83` (`r=1.01`) | `<0.1s` |
| `discrete_peel` *(2-module residual k-mer + VarPro)* | **`23.2`** | **`21.0`** | `0.83` (`r=0.75`) | `0.92` (`r=0.71`) | `0.67` (`r=0.64`) | `0.17` (`r=0.07`) | `1.7–11.4s` |
| `cnn_sgd` *(end-to-end RC 1D CNN)* | **`6.5`** | **`4.3`** | `0.75` (`r=0.61`) | `0.67` (`r=0.51`) | `0.17` (`r=0.28`) | `0.00` (`r=0.09`) | `4.7–9.1s` |
| `null_permuted_cnn` *(permuted labels)* | `<0` | `<0` | `0.00` (`r=0.00`) | `0.00` (`r=0.00`) | `0.00` (`r=0.00`) | `0.00` (`r=0.00`) | `4.7–9.1s` |

Raw per-seed results: [`results/rung1_m50_results.tsv`](results/rung1_m50_results.tsv) · Aggregated JSON: [`results/summary.json`](results/summary.json).

## Key Takeaways & Limitations

- **Clean, false-negative-free signal:** `oracle_true_pwms` stays at `r = 0.98–1.01` across the entire ladder (`M50 > 48`), `null_permuted_cnn` stays identically `0.00`, `cnn_sgd` cleanly crosses 50% at **`M50 = 6.5`**, and even a minimal 2-module discrete residual peeler (`discrete_peel`) shifts $M_{50}$ by **~3.6× (`6.5 → 23.2`)** while still leaving clean headroom (`23.2` vs Oracle `>48`) at `M_bg = 48` for stronger algorithms.
- **Limitations (Track 1 synthetic):** This is a Track 1 additive continuous-PWM masking benchmark with 2 seeds and sharp (`conc = 0.08`) 7-bp PWMs; it does not yet include 3D steric interactions, overlapping motifs, or real expression data (planned for Rungs 2–3 and Track 2 `PWM500` / real-data benchmarks).

---

## Mini-Wolfram 72-Algorithm Factored DSL Enumeration (`enumerate_algos.py`)

To test whether exhaustive enumeration over a factored learning-algorithm DSL (1) recovers known working algorithms, (2) rejects weak/do-nothing algorithms rapidly, and (3) diagnoses missing primitives, we enumerated all **72** combinations of:
- `proposer` ∈ `{kmer6_corr, kmer6_ttest, kmer6_tail_enrich}`
- `residual_mode` ∈ `{one_pass, greedy_peel, batch_peel}`
- `refinement` ∈ `{none_raw, pwm_polish_1}`
- `gate` ∈ `{val_mse, twin_half}`
- `calibrator` ∈ `{ridge_varpro, floor_ridge}`

Command:
```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python benchmarks/algo_eval_ic50/enumerate_algos.py
```

- **Stage 1 (Fast Micro-Screen at `M_bg = 16`, seed 0):** Screened all 72 algorithms in `198.5s` on CPU. Every `one_pass` baseline fell to the bottom (`rec = 0.33, r = 0.30–0.31`), while `tail_enrich + batch_peel + pwm_polish_1 + twin_half` hit `rec = 1.00, r = 0.93` in `2.17s`.
- **Stage 2 (Held-out $M_{50}$ Ladder on fresh seeds `10, 11`, `M_bg ∈ {0, 4, 16, 48}`):**

| Method | `M50_rec` | `M50_ratio` | `M_bg = 0` | `M_bg = 4` | `M_bg = 16` | `M_bg = 48` |
|---|---:|---:|---:|---:|---:|---:|
| `oracle_true_pwms` *(information ceiling)* | **`>48`** | **`>48`** | `1.00` (`r=0.99`) | `1.00` (`r=0.99`) | `1.00` (`r=0.98`) | `0.75` (`r=0.97`) |
| `kmer6_tail_enrich\|batch_peel\|pwm_polish_1\|twin_half\|ridge_varpro` *(#1 DSL winner)* | **`24.3`** | **`20.6`** | `1.00` (`r=0.78`) | `0.92` (`r=0.78`) | `0.75` (`r=0.61`) | `0.08` (`r=0.13`) |
| `kmer6_tail_enrich\|greedy_peel\|pwm_polish_1\|twin_half\|ridge_varpro` | `22.0` | `17.9` | `0.92` (`r=0.75`) | `0.83` (`r=0.76`) | `0.67` (`r=0.55`) | `0.08` (`r=0.10`) |
| `kmer6_tail_enrich\|batch_peel\|pwm_polish_1\|twin_half\|floor_ridge` | `21.2` | `15.1` | `1.00` (`r=0.79`) | `0.83` (`r=0.78`) | `0.67` (`r=0.49`) | `0.00` (`r=0.08`) |
| `kmer6_ttest\|greedy_peel\|none_raw\|val_mse\|ridge_varpro` *(known `discrete_peel` ref)* | `19.3` | `16.6` | `1.00` (`r=0.80`) | `0.92` (`r=0.69`) | `0.58` (`r=0.51`) | `0.08` (`r=0.12`) |
| `kmer6_corr\|one_pass\|none_raw\|val_mse\|ridge_varpro` *(known `one_pass` ref)* | `2.3` | `1.3` | `1.00` (`r=0.78`) | `0.33` (`r=0.24`) | `0.00` (`r=0.00`) | `0.00` (`r=0.03`) |

Raw artifacts: [`results/dsl_stage1_screen.tsv`](results/dsl_stage1_screen.tsv), [`results/dsl_stage2_m50.tsv`](results/dsl_stage2_m50.tsv), [`results/dsl_stage2_summary.json`](results/dsl_stage2_summary.json).

### Diagnostic conclusion from enumeration
1. **Positive control passed:** Enumeration cleanly separated `one_pass` (`M50 = 2.3`) from `greedy_peel` (`M50 = 19.3`) and surfaced a faster, stronger held-out combination (`tail_enrich + batch_peel + pwm_polish_1 + twin_half`, `M50 = 24.3`).
2. **Missing primitive diagnosed:** Even the best of all 72 DSL algorithms still collapses at `M_bg = 48` (`0.08` vs Oracle `0.75`, `r = 0.97`). Because each individually 1-step-polished strong motif leaves ~15–20% approximation error, 48 imperfect strong motifs accumulate enough residual variance to drown the rare motifs. Pushing $M_{50}$ from `24` toward `>48` therefore requires adding a **joint continuous bank-refinement primitive** (e.g., VarPro / Gauss–Newton / Adam polishing of all peeled PWMs jointly between peeling rounds).

---

## Adding the Missing Primitive: Interleaved Discrete Peeling ↔ Joint Continuous Bank Refinement (`test_joint_refine.py`)

Adding `joint_refine_bank` (short validation-gated AdamW polishing of all peeled PWMs, thresholds `tau`, and linear weights simultaneously between discrete peeling batches) immediately lifted $M_{50}$ further on the exact same held-out Stage 2 seeds (`10, 11`):

Command:
```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python benchmarks/algo_eval_ic50/test_joint_refine.py
```

| Method | `M50_rec` | `M50_ratio` | `M_bg = 0` | `M_bg = 4` | `M_bg = 16` | `M_bg = 48` |
|---|---:|---:|---:|---:|---:|---:|
| `oracle_true_pwms` *(information ceiling)* | **`>48`** | **`>48`** | `1.00` (`r=0.99`) | `1.00` (`r=0.99`) | `1.00` (`r=0.98`) | `0.75` (`r=0.97`) |
| **`interleaved_peel_joint_refine`** *(closed loop)* | **`29.6`** | **`31.3`** | `1.00` (`r=0.86`) | `1.00` (`r=0.89`) | `0.92` (`r=0.74`) | `0.17` (`r=0.34`) |
| `peel_then_joint_refine` *(post-hoc composition)* | `30.1` | `24.8` | `1.00` (`r=0.84`) | `0.92` (`r=0.86`) | `0.83` (`r=0.68`) | `0.25` (`r=0.22`) |
| `hillclimb_best` *(11/54 evals on single M=48 seed)* | `25.8` | `23.7` | `1.00` (`r=0.84`) | `1.00` (`r=0.88`) | `0.75` (`r=0.63`) | `0.17` (`r=0.25`) |
| `dsl_v1_winner_no_joint` *(v1 DSL ceiling)* | `24.3` | `20.6` | `1.00` (`r=0.78`) | `0.92` (`r=0.78`) | `0.75` (`r=0.61`) | `0.08` (`r=0.13`) |

Raw artifacts: [`results/hillclimb_trace.json`](results/hillclimb_trace.json), [`results/joint_refine_m50.tsv`](results/joint_refine_m50.tsv), [`results/joint_refine_summary.json`](results/joint_refine_summary.json).

### Meta-search takeaways
- **Monotonic `M50_ratio` progression across generations:** `one_pass` (`1.3`) → `cnn_sgd` (`4.3`) → `discrete_peel` (`16.6`) → `dsl_v1_winner` (`20.6`) → `peel_then_joint_refine` (`24.8`) → **`interleaved_peel_joint_refine` (`31.3`, 7.3× above `cnn_sgd`)**.
- **Hill-climbing lesson (negative/diagnostic):** Coordinate hill-climbing converged in `11/54` evaluations (5× faster than full grid), but optimizing on a **single noisy near-floor seed (`M_bg = 48`, seed 0)** selected `post_only` (`M50_ratio = 23.7`) and missed `interleaved` (`M50_ratio = 31.3`). Meta-level hill-climbing should therefore score candidates on a **multi-rung objective** (e.g., `M_bg = 16` + `M_bg = 48`) rather than one noisy point.
- **Remaining gap (`31.3` vs Oracle `>48`):** Still clean headroom at `M_bg = 48` (`0.17, r = 0.34` vs Oracle `0.75, r = 0.97`) for testing bank-pruning/merging of duplicate shifted filters and larger-scale Track 2 (`PWM500`) transfer.

---

## Experiment 1: Middle-Ground Bank Consolidation on Rung 1 (`test_rung1_consolidate.py`)

Adding a middle-ground consolidation operator (`consolidate_bank`: merge post-refinement duplicate/shifted filters with `|corr| > 0.65` and prune weak filters whose removal does not worsen validation MSE by `> 1e-3`) pushed **`M50_ratio` from `31.3` → `43.2`** (**10× above `cnn_sgd`**) on the exact same held-out Stage 2 seeds (`10, 11`):

| Method | `M50_rec` | `M50_ratio` | `M_bg = 0` | `M_bg = 4` | `M_bg = 16` | `M_bg = 48` |
|---|---:|---:|---:|---:|---:|---:|
| `oracle_true_pwms` *(ceiling)* | **`>48`** | **`>48`** | `1.00` (`r=0.99`) | `1.00` (`r=0.99`) | `1.00` (`r=0.98`) | `0.75` (`r=0.97`) |
| **`interleaved_consolidated`** *(+ merge/prune)* | **`33.4`** | **`43.2`** | `1.00` (`r=0.85`) | `1.00` (`r=0.88`) | **`1.00` (`r=0.88`)** | **`0.25` (`r=0.46`, `R²=0.88`)** |
| `interleaved_no_consolidate` *(prev best)* | `29.6` | `31.3` | `1.00` (`r=0.86`) | `1.00` (`r=0.89`) | `0.92` (`r=0.74`) | `0.17` (`r=0.34`, `R²=0.85`) |

Raw artifacts: [`results/rung1_consolidate_m50.tsv`](results/rung1_consolidate_m50.tsv), [`results/rung1_consolidate_summary.json`](results/rung1_consolidate_summary.json).

---

## Experiment 2 (Rung 2): Full 3-Way Mix — Top-Down + Bottom-Up + Middle-Ground Split Bridge (`test_rung2_3way_mix.py`)

Tests all three directions simultaneously across `M_bg ∈ {0, 4, 16, 40}` (fresh seeds `20, 21`):
- **Top-down:** `4 + M_bg` supplied PWMs perturbed with Gaussian noise (`SD = 0.45`).
- **Middle-ground exception (*ick*):** 2 supplied general motifs hide a supported 3' flanking base that flips the effect sign (`+2.0 → -2.0`).
- **Bottom-up:** 6 withheld rare motifs (`p = 0.08, β = ±2.0`) absent from priors + 4 null controls (`β = 0.0`).

| Method | `M50_rare` (`r`) | `sup_rec` (top-down) | `exc_rec` (*ick* split) | `mean_test_R²` | `M_bg = 40` (`R²`, `exc`) |
|---|---:|---:|---:|---:|---|
| `oracle_full_truth` *(ceiling)* | **`>40`** (`>40`) | `1.00` | `1.00` | **`0.955`** | `R²=0.98`, `exc=1.00` |
| **`mixed_3way_bridge`** *(Top-Down + Split Bridge + Bottom-Up)* | **`33.4`** (`29.7`) | **`1.00`** | **`0.81`** | **`0.929`** | **`R²=0.969`, `exc=0.50`** |
| `bottom_up_only` *(zero priors, consolidated)* | `31.9` (`35.2`) | `0.94` | `0.69` | `0.868` | `R²=0.887`, `exc=0.00` |
| `top_down_refined` *(refine supplied PWMs only)* | `<0` (`<0`) | `1.00` | `0.00` | `0.707` | `R²=0.936`, `exc=0.00` |
| `top_down_only` *(frozen supplied PWMs)* | `<0` (`<0`) | `1.00` | `0.00` | `0.685` | `R²=0.91`, `exc=0.00` |

Raw artifacts: [`results/rung2_3way_results.tsv`](results/rung2_3way_results.tsv), [`results/rung2_3way_summary.json`](results/rung2_3way_summary.json).

### Takeaways from Experiment 2
- **Mixing beats every pure paradigm:** `mixed_3way_bridge` preserves `1.00` top-down supplied recovery (zero collapse), recovers `81%` of hidden flanking exceptions (`exc_rec = 0.81` vs `0.00` for top-down and `0.69` for bottom-up, and `0.50` vs `0.00` at `M_bg = 40`), achieves `M50_rare = 33.4`, and reaches `mean_test_R² = 0.929` (vs Oracle `0.955`).
- **Diagnostic detail preserved:** Pure `bottom_up_only` still edged out `mixed_3way_bridge` on `M50_rare_r` (`35.2` vs `29.7`) because `mixed_3way_bridge` ran a single-pass bottom-up stage rather than full interleaved consolidation on the residual — a clean next upgrade.

---

## Rung 2 v2: Upgraded `mixed_3way_v2` (`test_rung2_v2.py`)

Upgrading `mixed_3way_bridge` with interleaved bottom-up consolidation (protecting top-down supplied motifs) plus a second-pass middle-ground *ick* split check on the cleaner post-peeling residual closed that gap completely on the exact same Rung 2 seeds (`20, 21`):

- **`mixed_3way_v2`:** **`M50_rare = >40` (`r: >40`)**, **`sup = 1.00`**, **`exc = 0.88`**, **`mean_test_R² = 0.938`** (vs Oracle `>40`, `1.00`, `1.00`, `0.955`) — dominating every pure paradigm and `mixed_3way_v1` on every metric simultaneously (`1.00` across supplied, exception, and rare recovery on all 6 runs at `M_bg ∈ {0, 4, 16}`).
- Raw artifacts: [`results/rung2_v2_results.tsv`](results/rung2_v2_results.tsv), [`results/rung2_v2_summary.json`](results/rung2_v2_summary.json).

---

## Rung 3: Realistic Degenerate 9-bp PWM + Power-Law Masking Bridge (`test_rung3_degenerate_bridge.py`)

Stress-tests whether Rung 1–2 gains survive realistic fuzzy 9-bp PWMs (`conc = 0.25`, `L = 100` bp, `N_train = 2,400`, power-law masking density `M_bg ∈ {8, 24, 60}`, 6 rare strong targets at `p = 0.06, β = ±2.0`, 4 null controls, seeds `30, 31`):

| Method | `M50_rec` | `M50_ratio` | `M_bg = 8` | `M_bg = 24` | `M_bg = 60` |
|---|---:|---:|---|---|---|
| `oracle_true_pwms` *(information ceiling)* | **`>60`** | **`>60`** | `1.00` (`r=0.97`, `R²=0.93`) | `0.92` (`r=0.98`, `R²=0.95`) | `0.92` (`r=0.96`, `R²=0.95`) |
| **`mixed_75pct_prior_gapped`** *(75% perturbed priors + gapped BU)* | **`31.3`** | **`26.4`** | **`0.92` (`r=0.78`, `R²=0.88`)** | **`0.67` (`r=0.54`, `R²=0.86`)** | **`0.08` (`r=0.13`, `R²=0.76`)** |
| `bottom_up_gapped_consolidated` *(+ `3-gap2-3` seeds, zero priors)* | `<8` | `<8` | `0.42` (`r=0.46`, `R²=0.73`) | `0.08` (`r=0.09`, `R²=0.55`) | `0.00` (`r=0.00`, `R²=0.27`) |
| `bottom_up_kmer6_consolidated` *(contiguous 6-mer, zero priors)* | `<8` | `<8` | `0.42` (`r=0.44`, `R²=0.65`) | `0.17` (`r=0.06`, `R²=0.51`) | `0.00` (`r=0.08`, `R²=0.21`) |
| `cnn_sgd` *(end-to-end 9-bp RC CNN)* | `<8` | `<8` | `0.08` (`r=0.19`, `R²=0.54`) | `0.00` (`r=0.11`, `R²=0.29`) | `0.00` (`r=0.07`, `R²=0.20`) |

Raw artifacts: [`results/rung3_degenerate_results.tsv`](results/rung3_degenerate_results.tsv), [`results/rung3_degenerate_summary.json`](results/rung3_degenerate_summary.json).

### Diagnostic conclusion from Rung 3 (direct bridge to `PWM500`)
1. **Top-down + bottom-up mixing is decisive under realistic degeneracy:** Every zero-prior baseline (`cnn_sgd`, `kmer6`, `gapped`) collapses below 50% already at `M_bg = 8` (`M50 < 8`, `R² = 0.20–0.27` at `M_bg = 60`), whereas `mixed_75pct_prior_gapped` sustains **`M50_rec = 31.3` (`M50_ratio = 26.4`)** and **`R² = 0.88 → 0.86 → 0.76`**.
2. **Next missing primitive diagnosed:** Even with 75% priors, `mixed_75pct_prior_gapped` drops to `0.08` at `M_bg = 60` (`R² = 0.76` vs Oracle `0.95`) because the remaining 15 uncatalogued fuzzy 9-bp background motifs have too many mismatches for exact-match 6-mer / `3-gap2-3` seeds to peel cleanly. Closing `M_bg = 60` toward the Oracle points directly to **mismatch-tolerant / Huddinge-neighborhood seed pooling** (like `autoseed`) or a **tangent-orthogonal free CNN block** alongside the discrete peeler.




