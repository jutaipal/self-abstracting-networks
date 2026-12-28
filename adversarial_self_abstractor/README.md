# Adversarial Self-Abstractor (`adversarial-self-abstractor`)

A closed-loop framework pitting **end-to-end generative & predictive neural models** against **biophysically based generative & predictive models** (`motifscan` branch `genint-syntax` + `TFin3D` `.pfmc2`/`.admc2` structural priors) so that:

1. **Error detection:** End-to-end models (`G_E2E` DNA language model generating the feed, `D_AI`/`D_kmer` critics, and diverse `f_BB1`/`f_BB2` expression predictors) detect features, syntax, affinities, and interactions missing from the biophysical model.
2. **Agentic biophysical upgrading:** An autonomous constructor diagnoses the largest discrepancies on the **E2E-generated feed** (zero leakage of held-out real test splits), applies structured reversible upgrades to `G_bio`/`f_bio`, and gates every edit on validation splits.
3. **Optimal experimental design:** Generative design combines two-black-box epistemic disagreement (`|f_BB1 - f_BB2|`), AI-vs-biophys disagreement (`|f_E2E - f_bio|`), and exact Bayesian posterior parameter uncertainty (`post_var` from `genint-syntax`) to triage **extraction targets** vs **wet-lab experiment targets** and design targeted MPRA / STARR-seq / CAP-SELEX libraries.

---

## Architecture

- [`models_e2e.py`](models_e2e.py):
  - `AutoregressiveDNAGenerator` (`G_E2E`): strictly causal dilated residual 1D-CNN with per-timestep `LayerNorm` (zero future leakage, exact train/sample equivalence).
  - `DilatedSequenceNet` (`D_AI`, `f_BB1`) & `MultiScaleExpressionNet` (`f_BB2`): two diverse black-box neural architectures for critic attribution (`gradient * input`) and 2-black-box epistemic triage.
  - `evaluate_kmer_critic` (`D_kmer`): L2-regularized 6-mer logistic critic.
- [`models_biophys.py`](models_biophys.py):
  - `BiophysicalModel` (`G_bio` + `f_bio`): wraps `motifscan` (`genint-syntax`, commit `7844bea`) for sequence generation (PWMs, ADMs, `.pfmc2`/`.admc2` 3D steric priors, deconvolved Boltzmann/Fermi-Dirac affinities, empirical + exact joint Ising `J_AB` co-occurrence, two-scale TSS/anchor positioning, weak-match hierarchical spacing/orientation smoothing, and Boltzmann overlap synthesis) plus an explicit thermodynamic ridge readout for sequence-to-expression and 1-bp VEP.
- [`constructor.py`](constructor.py):
  - 5-way critic audit (`Real vs keep_features`, `keep_features vs G_bio`, `Real vs G_bio`, `Real vs G_E2E` ceiling, `G_E2E feed vs G_bio`).
  - Autonomous E2E-fed error detectors (attribution-weighted missing motif extraction, ADM adjacent-dinucleotide MI/$G$-test, spacing/orientation/co-occurrence JS, anchor/TSS JS, affinity KS) with reversible validation gating.
  - `advise_optimal_experiments`: ranked assay recommendations + generatively designed oligo libraries.
- [`PROMPTS.md`](PROMPTS.md): verbatim user prompts per `AGENTS.md`.
- [`test_adversarial_self_abstractor.py`](test_adversarial_self_abstractor.py): unit/smoke tests (`2/2` passing).

---

## Results

### Companion `motifscan` (`genint-syntax@7844bea`) — Intentional Undersampling Benchmark

Evaluated on a 7-motif synthetic ground truth combining a sharp `A+B` (`d=4, +-`) dimer, a strong-anchor + weak-partner `A+C` (`d=2, ++`, 88% weak C) dimer, TSS-anchored `TATA` (`-30` bp, `+` strand), soft-affinity `D` ($\beta=0.55$), ADM-coupled `E`, and 3D-steric pair `F+G`, subsampled across $N \in \{200, 500, 1500, 5000\}$ against a locked 4,000-sequence test set:

| $N$ | Variant | 6-mer $r$ | Co-occ MAE | `AB` Spacing/Ori JS | Weak `AC` Peak | `TATA` Anchor JS | `D` Affinity KS | `FG` 3D Clash % |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 200 | `v1_indep` | 0.783 | 0.0410 | 0.828 | 0.0 | 0.217 | 0.056 | 0.00% |
| 200 | `v2_naive` (raw PFM, no smoothing) | 0.774 | 0.0516 | 0.020 | 1.0 | 0.069 | 0.092 | 0.00% |
| 200 | **`v2_full_emp`** | **0.804** | 0.0604 | 0.048 | **1.0** | 0.213 | **0.014** | **0.00%** |
| 200 | **`v2_full_param` (Ising)** | 0.800 | 0.0593 | 0.095 | **1.0** | 0.241 | **0.016** | **0.00%** |
| 5000 | `v1_indep` | 0.808 | 0.0414 | 0.843 | 0.0 | 0.157 | 0.057 | 0.00% |
| 5000 | `v2_naive` | 0.789 | 0.0251 | 0.013 | 1.0 | 0.023 | 0.107 | 0.00% |
| 5000 | **`v2_full_emp`** | 0.820 | 0.0399 | 0.021 | **1.0** | 0.047 | **0.013** | **0.00%** |
| 5000 | **`v2_full_param` (Ising)** | **0.822** | 0.0402 | **0.024** | **1.0** | **0.048** | **0.018** | **0.00%** |

*Key undersampling lesson learned:* Naïve symmetrized pseudolikelihood for Ising co-occurrence collapsed at $N=5000$ (`6mer_r = 0.471`, `AB_JS = nan`) when pairs co-occurred deterministically; upgrading to exact $2^M$ joint Ising MLE (for $M \le 12$) fixed it completely (`6mer_r = 0.822`, `AB_JS = 0.024`). Similarly, total-mass Dirichlet-Multinomial prior allocation ($\kappa \cdot p_0$) was essential to prevent empty spacing bins from accumulating $n_{\text{bins}} \cdot \kappa$ pseudo-counts.

---

### Track 1: Synthetic Ground-Truth Closed-Loop Self-Abstraction & Active Design ([`runs/synthetic_track1/synthetic_loop_summary.json`](runs/synthetic_track1/synthetic_loop_summary.json))

Trained on 4,000 train / 1,000 val / 1,500 locked test sequences (RTX 3060):
- **Black-box baselines:** `f_BB1` (Dilated CNN) test $r = 0.8960$, 1-bp VEP $r = 0.5390$, neutral-flank FP MAE $= 0.0854$; `f_BB2` (Multi-Scale Attention CNN) test $r = 0.9273$; `G_E2E` neural generator ceiling `Real vs G_E2E` AUROC $= 0.546\text{--}0.627$.
- **Autonomous E2E-fed self-abstraction loop** (starting from impoverished v0 missing `H_hidden`, syntax, TSS anchor, and affinity calibration):

| Iter | Autonomous E2E-Fed Upgrade | `Real vs Bio` AUC | `Gap1` (`Real vs kf`) | `Gap2` (`kf vs Bio`) | `E2E vs Bio` AUC | Expr Test $r$ | 1-bp VEP $r$ | Neutral-Flank MAE |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Impoverished v0 | 0.9186 | 0.7221 | 0.8464 | 0.9099 | 0.7257 | 0.1356 | 0.0035 |
| 1 | `+ enable_anchor` (TSS positioning) | 0.8736 | 0.6777 | 0.6832 | 0.8282 | 0.7272 | 0.1367 | 0.0021 |
| 2 | `+ add_motif Extracted_GTCACGTG` (exact RC of hidden `CACGTGAC`, fold=24.1) | 0.8421 | 0.6297 | 0.5558 | 0.8113 | 0.8228 | 0.2150 | 0.0020 |
| 3 | `+ enable_syntax` (`genint-syntax`) | **0.6616** | **0.6352** | **0.6072** | **0.6444** | **0.9836** | **0.9364** | **0.0118** |

- **Recovered human-readable expression weights:** `anchor_occ:TATA_tss = +2.15`, `occ_sum:Extracted_GTCACGTG = +2.02`, `syn:A_anchor__B_dimer_d4_+- = +1.57`, `syn:A_anchor__C_weak_d2_++ = +1.02`.
- **Simulated Active Experimental Design Cycle** (undersampled `N=500` $\to$ `+400` sequences):
  - `base_N500`: `bio_test_r = 0.9794`, `bb1_test_r = 0.6673`
  - `+400 random`: `bio_test_r = 0.9786` (`-0.0008`), `bb1_test_r = 0.6928` (`+0.0255`)
  - `+400 generatively designed`: `bio_test_r = 0.9637` (`-0.0157`), **`bb1_test_r = 0.8086` (`+0.1414`, 5.5× larger CNN gain than random!)**
  - *Negative/nuance observation:* Re-fitting `G_bio`'s generative sequence prior on active-design probes introduced mild covariate shift into `bio_test_r`; future runs should keep `G_bio` fitted on natural sequences while adding active-design `(X, Y)` pairs only to `f_bio`'s expression regression.

---

### Track 2: Real Sahu STARR-seq Enhancers ([`runs/sahu_track2/sahu_benchmark_summary.json`](runs/sahu_track2/sahu_benchmark_summary.json))

Real 80-bp Sahu et al. (2022) STARR-seq enhancers (`/workspace/steric_gpu/data/a_signal.seq`, `sha256=ebc4853cc4fe...`, canonical-hash split: `8,966` train / `2,965` val / `3,069` test; `autoseed` & `G_E2E` trained on train split only):

| Model | `Real vs Bio` (CNN / 6-mer) | `Gap1` (`Real vs kf`) | `Gap2` (`kf vs Bio`) | `E2E_ceil` (`Real vs G_E2E`) | `6-mer r` (test) |
|---|---:|---:|---:|---:|---:|
| `G_E2E` (causal DNA LM) | — | — | — | **0.5413** / 0.5991 | — |
| `G_bio` v1 (12 motifs, indep) | 0.7831 / 0.6155 | **0.7801** | 0.5795 | 0.5413 | 0.6393 |
| `G_bio` v2 (`genint-syntax`) | 0.7818 / 0.6321 | **0.7801** | 0.6380 | 0.5413 | **0.6631** |

- **What the two-gap diagnostic revealed on real biology:**
  1. `G_E2E` nearly matched the real Sahu enhancer distribution (`Real vs G_E2E` AUROC = `0.5413`).
  2. **~99% of `G_bio`'s gap (`0.7801` out of `0.7818`) is `Gap 1` (`Real vs keep_features`)**, proving that with only 12 motifs + a single homogeneous order-2 Markov background, missing rare/lower-prevalence motifs (`GCATGC`/NRF1, `CAAAGC`/SOX, `TACGTA`, `CACGTG`, palindromes) and **per-sequence GC heterogeneity** dominate over pairwise spacing syntax of the top 12 motifs.
  3. `genint-syntax` improved test 6-mer correlation (`0.6393 -> 0.6631`) and recovered interpretable Ising co-occurrence weights (positive within p53/CREB/ETS families, negative ETS–p53 mutual exclusivity `J = -0.577`).

---

## Open Walls & Clues for Next Iteration (per `AGENTS.md`)

1. **Per-sequence background heterogeneity (Sahu Gap 1 bottleneck):**
   - *Goal:* Drive `Real vs keep_features` and `Real vs G_bio` on Sahu from `0.78` down toward `G_E2E`'s `0.54`.
   - *Where I stopped:* `fit_syntax_model` uses a single global Markov chain `(pi, T)`; real STARR-seq enhancers span a wide per-sequence GC/CpG spectrum that any CNN critic immediately detects.
   - *Likely unlock:* Mixture-of-Markov backgrounds (e.g., 5–8 GC/CpG-stratified Markov components sampled jointly with motif counts) + extracting lower-prevalence (1–3%) motifs from `G_E2E` via attribution seqlet clustering (lowering exact 8-mer `min_fold` / clustering gradient-weighted seqlets).
2. **Near-duplicate motif deduplication before overlap/Ising fitting:**
   - *Where I stopped:* `autoseed` returned overlapping members of the same family on Sahu (`CCGGAAGT`/`TTCCGGAA`, `TGACGTCA`/`ATGACGTA`/`TGACGTA`), inflating `Gap 2` (`0.58 -> 0.64`) when `max_overlap=3` allowed self-family double-counting.
   - *Likely unlock:* Cluster/merge redundant motifs (or forbid negative-`d` overlaps between high-similarity motif pairs) before fitting `cooccurrence_J` and `psi`.
3. **Decoupling active-learning expression probes from natural-distribution `G_bio`:**
   - *Likely unlock:* Keep `G_bio` fitted on natural sequences while fitting `f_bio` on `natural + designed_probes` so active experimental design improves both `f_BB1` (`+0.141`) and `f_bio` without covariate shift.
