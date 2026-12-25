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
