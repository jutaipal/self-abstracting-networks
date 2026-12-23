# Unified Four-Cell VEP & GAME Benchmark Suite

Shared benchmark specification and evaluator separating **total-sequence scoring** from **sequence-variant (1-bp SNV) scoring** at both the **total** and **feature/mechanism** levels across all three data tiers — with identical metrics in native in-process and GAME HTTP/Apptainer execution.

## Why four cells?

Literature synthesis (`variant_effects.pdf`) and the `variant-clutter-evaluation` policy in `AGENTS.md` show that strong sequence-level accuracy can coexist with 50–100× causal variant-effect compression, unstable low-prominence signs, and neutral-background clutter. Evaluating only total sequences or only full-motif insertions conflates these effects. Every task bundle is therefore scored on four explicit scorecards:

| Cell | Key | What is measured |
|---|---|---|
| **1. Total sequence × Total level** | `seq_total` | Held-out $r$, Spearman $\rho$, $R^2$, MSE, `p99`/`worst1`/3-SD catastrophic errors (or AUROC/AUPRC for binary controls) **plus background-redraw invariance** (`uniform_keep_sites`, `markov_keep_sites`, `dinuc_keep_sites`, `dinuc_full`) classifying cancelling wiggle vs. variance-adding noise vs. real distributed signal. |
| **2. Total sequence × Feature level** | `seq_feature` | Equal-weight motif/feature insertion probes (`slope` $\beta_{\text{ins}}$, compression $1/\beta$, signed sensitivity, matched `spec95`, `null_to_causal_energy`) and carrier-stratified total-sequence predictive errors (explicitly marked as predictive strata, not mechanistic truth, on raw experimental tasks). |
| **3. Sequence variant × Total level** | `var_total` | Paired 1-bp SNV $\widehat{\Delta y} = f(x_{\text{alt}}) - f(x_{\text{ref}})$: pooled **and within-locus** $r, \rho$, MSE, sign auROC, **calibration slope $\beta_{\text{SNV}}$** and compression $1/\beta_{\text{SNV}}$, **train-locus vs. held-out-locus** leakage/memorization control, and multi-seed ensemble lift & sign-flip rate (`evaluate_ensemble_stability`). |
| **4. Sequence variant × Feature level** | `var_feature` | Causal SNVs stratified by `rare_strong`, `common_strong`, `rare_weak`, `common_weak` ($\beta$, $1/\beta$, sign accuracy, matched `rate_spec95`, `ap_vs_neutral`, prominence-percentile sign stability) **plus chance-gain-filtered neutral background clutter SNVs** (`rms`, `p99`, `max_abs`, `null_to_causal_snv_energy`). |

## Three aligned benchmark tiers

1. **Tier 1 — Quantitative Synthetic (`builders/build_pwm500_vep.py`)**
   - Reuses [`PowerPanel`](../pwm500/v2/power.py) (628 JASPAR 2024 vertebrate PWMs, $C = 8$ contexts, power-law frequencies & amplitudes) with **sequence-defined smooth affinity ground truth** (`scan(x, F) @ W`) so every 1-bp SNV has exact $\Delta y_{\text{true}}$.
   - Supports `bg_mode=independent` (finite-sample shrinkage) and `bg_mode=collinear` (latent regulatory program clusters coupling active motifs with correlated decoy proxies and GC bias).
   - Neutral background SNVs are rescanned across all 628 PWMs (`max(|delta_true|) < 0.05`, i.e., < 5% of observation noise SD, `chance_gain_checked=1`).
2. **Tier 2 — Quantitative Feature-Kept Real Backgrounds (`builders/build_feature_kept.py`)**
   - Extends [`benchmarks/feature_keeping/ground_truth.py`](../feature_keeping/ground_truth.py) on checksum-verified 80-bp Sahu (`a_signal.seq`) and DREAM (`demo_train.txt`) sequences with 48 training-ranked exact words (32 signed active + 16 null decoys).
   - Emits fail-closed `uniform_keep_sites` and training-estimated 1st-order `markov_keep_sites` background redraws, `dinuc_full` controls, train & test causal 1-bp SNVs, chance-gain-filtered neutral SNVs (`sites(alt) == sites(ref)`), and equal-weight feature insertions.
3. **Tier 3 — Raw Experimental (`builders/build_experimental.py`)**
   - `exp_dream_demo`: verified DREAM 2022 `demo_train.txt` real measured yeast expression (canonical-hash 60:20:20 split; byte-identical `demo_val.txt` excluded; `dinuc_full` redraws).
   - `exp_dream_official`: full DREAM 2022 training + designed test sets (`random`, `native` in `sequences.tsv` and measured paired SNVs in `variants.tsv`).
   - `exp_sahu_signal_vs_shuffle`: verified Sahu `a_signal.seq` vs. `80bpshuffled.seq` binary classification (explicitly documented as a signal-vs-shuffled control, **not** measured inactive promoters).
   - `exp_sahu_quantitative`: ingestor for original quantitative Sahu et al. 2022 (`Zenodo 5101420` / `GEO GSE180158`) TSVs preserving cell type, group-aware exact/RC splits, and optional measured variant pairs.

## GAME interoperability (Native + Local HTTP + Apptainer)

- **Blinded sequence batching (`evaluator.py`):** All unique sequences across `sequences.tsv`, `redraws.tsv`, `variants.tsv` (`ref_seq`, `alt_seq`), and `insertions.tsv` (`pre_seq`, `post_seq`) are deduplicated and assigned randomized opaque IDs (`q_0000000`, ...). Predictors never receive labels, ref/alt pairing, split tags, or causal/null indicators.
- **Native execution:** `evaluate_native(bundle_dir, predict_fn)` runs directly in-process with zero HTTP/JSON overhead (for training loops and frequent checkpoints).
- **Local GAME HTTP execution:** `evaluate_game(bundle_dir, url)` sends standard GAME `POST /predict` (`readout: "point"`, 1 task for $C=1$ or $C$ named tasks for multi-context bundles) and shares the exact same `vep_metrics.py` code. `GamePredictorServer` wraps any local Python predictor for localhost testing.
- **Containerised GAME execution:** `evaluator.def` builds a minimal Apptainer image (`numpy==2.2.6` only) running `evaluator.py HOST PORT OUTPUT --bundle /data/bundle`.

## Verification status

Verified locally on CPU (`test_vep_game.py`, logged in `verification.log`):
- Controlled diagnostic checks (oracle, 10× compressed predictor, 4-seed cluttered ensemble) verified clean separation of correlation $r$, calibration slope $\beta$, null/causal SNV energy, and ensemble lift.
- Exact numerical equivalence (`max_pred_diff == 0.0`, `max_metric_diff == 0.0`, tolerance `< 1e-6`) verified between native in-process and live localhost GAME HTTP across all 6 built bundles (`pwm500_vep_independent_independent`, `pwm500_vep_independent_collinear`, `feature_kept_sahu`, `feature_kept_dream`, `exp_sahu_signal_vs_shuffle`, `exp_dream_demo`).
- Pending: Apptainer container build (`apptainer build`), full Zenodo/GEO quantitative Sahu and full official DREAM ingestion (large external downloads), and model evaluations (deferred until benchmark design is finalized).
