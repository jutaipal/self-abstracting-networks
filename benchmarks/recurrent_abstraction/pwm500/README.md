# Twin-Hasse Feedback Network — Track 2 (`PWM500 v2` + `vep-game-benchmarks`)

Research branch: `recurrent-abstraction` (branched from `main`, leaving `main` unchanged; merged `vep-game-benchmarks` at `deaaff4`).  
Date: 2026-12-23 / 2026-12-24.

## Purpose & Scope

This directory ports the verified Track 1 winner (`twin_v2_2h_hasse` from `../`) directly to **DNA sequence inputs (`L = 256` bp), real JASPAR 2024 vertebrate PFMs (`M = 500`, `C = 16` contexts), and the pinned `PWM500 v2` (`PowerPanel`) + `vep-game-benchmarks` (4-cell Native/GAME) evaluation stack** without duplicating simulator or evaluator logic.

> [!IMPORTANT]
> **Evaluation status:** Only unit tests, exact Native-vs-GAME HTTP equivalence, and a 14-fit CPU `smoke` integration preflight (`n = 128`) have been run in this CPU-only VM. **GPU `pilot` (`n = 4096`) and `full` (`n = 4096, 16384`) runs on RTX 3060 are pending.** No Track 2 empirical advantage is claimed until those GPU runs complete.

## Architecture (`seq_model.py` + `../matrix_ops.py`)

`TwinHasseSeqNet` (`fit_twin_hasse_seq`) preserves the exact minimal matrix-algebra core from Track 1 v2:

1. **Exact reverse-complement equivariant PWM front-end (`StrandTiedPWMConv`):** base-centered unit-norm filters `F` (`K × 4 × 16`), scanned identically on forward and reverse-complement strands with smooth max-site pooling (`logsumexp`) and physical sigmoid occupancy (`sigmoid(tau * (max_score - theta))`).
2. **Strictly disjoint `K = 2` twin replicas (`D1, D2`):** local Adam + Huber-winsorized sequence loss with fixed fast VarPro head on each half independently. Synchronization accepts updates **only** when both independent halves agree on **both** the filter displacement (`upd_cos > 0.20`) and readout direction (`b_cos > 0.20`), preventing cross-half noise superposition while letting genuine motifs polish cleanly.
3. **Exact fast 1-step IRLS Huber-robust VarPro readout + $\hat{\Sigma}_k^{-1/2}$ whitening + zero-grounded gate:** reuses `_fit_ridge_robust`, `_sym_inv_sqrt`, and `_kfold_zero_grounded_gate` directly from `../matrix_ops.py`.
4. **Reversible two-level Matrix Hasse Cover (`_kfold_readout_with_hasse`):** clusters **only the supplied prior PWMs** by shift/strand similarity (`thr_cos = 0.80`, zero truth or decoy labels), pools multi-member families at Level-1, tests member-specific *ick* exceptions on strictly out-of-fold Level-1 residuals, verifies OOF MSE improvement, and collapses into a single executable readout matrix `B_exec` (zero extra inference cost).
5. **Vectorized cross-half residual-window seeding (`_seed_windows_from_cross_half_residual`):** extracts stride-4 `16`-bp windows from high-residual sequences in one half, scores them strictly out-of-sample on the disjoint half in a single batched `F.conv1d` pass, and admits seeds only above `1.50 × max` over 20 target-label permutations.
6. **Uniform prior addition (start or mid-training):** prior PWMs are simply rows of `F` with an elastic anchor tether (`prior_tether = 0.005`) and bounded cosine leash (`prior_min_cos = 0.70`). Late priors append directly mid-training and are absorbed immediately by the next exact VarPro + Hasse cycle.

## Information Boundaries (`panel_utils.py`, `runner.py`)

All 7 arms are evaluated on identical `PowerPanel` splits (`check_splits` verified, genuine `perm=0` + split-wise permuted `perm=1`):

| Arm | Supplied Prior Information | Mechanism Tested |
|---|---|---|
| `cnn_denovo` | **None** (0 PWMs, 0 family IDs) | End-to-end AdamW `StrandTiedPWMConv` baseline (de novo) |
| `twin_denovo` | **None** (0 PWMs, 0 family IDs) | Autonomous discovery via `TwinHasseSeqNet` + cross-half window seeding |
| `cnn_prior_init` | **Imperfect partial prior bank** (`60%` of active PWMs stratified across `rare_strong`/`common_strong`/`rare_weak`/`common_weak` perturbed with `28%` Dirichlet column noise + `100%` of all `128` decoys unlabelled; `40%` of active motifs held out completely) | End-to-end AdamW CNN initialized from imperfect prior bank + plastic slots |
| `frozen_prior_ridge` | Same imperfect partial prior bank (frozen) | Validation-tuned ridge on frozen prior scan |
| `varpro_prior` | Same imperfect partial prior bank + plastic slots | Single-replica Adam + exact VarPro ablation (no twin split, no gate, no Hasse, no window seeder) |
| `twin_prior_hasse` | Same imperfect partial prior bank + prior-only family IDs + plastic slots | Full `TwinHasseSeqNet` (prior polishing + decoy suppression + Hasse family pooling + de novo missing discovery) |
| `twin_mid_prior_add` | `50%` of prior bank at cycle 0, remaining `50%` injected at `n_cycles // 2` | Seamless mid-training prior addition without retraining from scratch |

Evaluation reports overall clean MSE / $R^2$, matched-specificity (`spec95`) `rare_strong` power (`rs@95`) and AP (`rsAP`), **separate** `rare_strong` power on supplied (`supRS`) vs. held-out missing (`misRS`) motifs, held-out decoy specificity (`hSp95`), decoy RMS (`decRMS`), active slot count (`act`), runtime (`sec`), and CUDA peak memory (`peak_mb`).

## Verified Correctness, Live GAME Equivalence, and CPU Smoke Preflight (`smoke_artifacts/`)

1. **Unit tests (`test_seq_model.py`, `smoke_artifacts/test_seq_model.log`):** `6/6` passed (`16.4s` on CPU):
   - Exact forward/reverse-complement equivariance (`max diff < 1e-5`),
   - Imperfect prior bank stratification and zero supplied/missing overlap,
   - Zero false power under permuted labels (`max |B| < 1e-4`),
   - Mid-training prior addition + bit-identical deterministic replay (`max diff < 1e-6`),
   - Cross-half residual window seeder null rejection,
   - **Exact Native vs. live localhost GAME HTTP equivalence** on a real-JASPAR `PWM500-VEP` bundle.
   - Track 1 unit tests (`../test_model.py`) also verified `9/9` passing (`0.9s`).
2. **Audited Native vs. live localhost GAME HTTP check (`smoke_artifacts/game_equivalence.json`):**
   - Bundle: `pwm500_vep_independent_independent` (`1,432` blinded unique sequences across all 4 VEP cells)
   - `max_pred_diff = 0.0`, `max_metric_diff = 0.0` (tolerance `1e-6`)
   - Runtime: `native_s = 0.5627s`, `game_http_s = 0.7329s` (`1.303×` HTTP/JSON overhead).
3. **Audited 14-fit CPU `smoke` preflight (`n = 128`, `seed = 68001`, `smoke_artifacts/summary.tsv`):**
   - Integration / null-safety / resume verification only (`n = 128` has 64 sequences per twin half vs. 451 total filters, too small for detector learning).
   - Completed all 14 fits cleanly (`82.1s` CPU total); immediate resume skipped all 14 checkpoints in `2.97s` with byte-identical `summary.tsv` (`RESUME IDENTICAL OK`).
   - On `perm = 1` (permuted null), `frozen_prior_ridge` and `varpro_prior` overfit severely (`MSE 143.32 / 140.91`, `decRMS 2.261 / 3.568`, `act 427 / 451`), whereas `twin_denovo`, `twin_prior_hasse`, and `twin_mid_prior_add` remained near null MSE (`117.75 / 117.60 / 117.59`, `decRMS 0.000 / 0.096 / 0.088`, `act 0 / 2 / 3`).

## Known Limitations

- `PWM500 v2` uses a synthetic additive smooth-occupancy expression simulator over real JASPAR 2024 vertebrate PFMs; it tests motif discovery, masking, decoy suppression, and prior integration under known truth, not full chromatin/epistatic biology.
- On the GPU `pilot` and `full` runs, monitor `misRS` (missing rare-strong de novo recovery) and `twin_denovo` vs. `cnn_denovo` carefully — if `upd_cos > 0.20` is too strict for early-cycle random plastic filters on DNA sequences, that will surface clearly in the `pilot` (`n = 4096`) comparison before committing to `full`.

## Running on the RTX 3060 Linux Workstation

`launch.sh` is `flock`-protected, deterministic (`CUBLAS_WORKSPACE_CONFIG=:4096:8`), reuses `$HOME/pwm500-runs/venv/bin/python` and the pinned JASPAR 2024 file if already installed (or bootstraps via `../../pwm500/linux.sh smoke`), runs unit tests + CPU smoke preflight first, and checkpoints every finished fit atomically to `$HOME/recurrent-abstraction-pwm500/<mode>/<stage>/fits/*.json` so any interruption resumes cleanly.

**Step 1 — Run the 2-seed GPU `pilot` (`n = 4096`, `perm ∈ {0, 1}`, 28 fits, recommended first):**

```bash
cd ~/self-abstracting-networks
git fetch origin && git checkout recurrent-abstraction && git pull --ff-only
nohup bash benchmarks/recurrent_abstraction/pwm500/launch.sh pilot independent \
  > ~/recurrent-abstraction-pwm500-pilot.log 2>&1 < /dev/null &
tail -f ~/recurrent-abstraction-pwm500-pilot.log
```

**Step 2 — After inspecting `pilot` results, run the 6-seed `full` benchmark (`n ∈ {4096, 16384}`, `perm ∈ {0, 1}`, 168 fits):**

```bash
nohup bash benchmarks/recurrent_abstraction/pwm500/launch.sh full independent \
  > ~/recurrent-abstraction-pwm500-full.log 2>&1 < /dev/null &
```

(Replace `independent` with `aligned` or `opposed` to run the additional `PowerPanel` correlation modes.)
