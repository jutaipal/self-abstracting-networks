# Recursive H-ASA (Hierarchical Adversarial Self-Abstraction) — Agent & Technical Verification Report

> **Audience:** Autonomous AI agents, automated verifiers, and engineering/scientific reviewers.  
> **Paired Human Research Brief (4-page *Nature*/*Science* style):** [`HASA_Recursive_Director_Report.pdf`](HASA_Recursive_Director_Report.pdf)  
> **Lean 4 Proofs:** [`HASADirectingTheory.lean`](adversarial_self_abstractor/proofs/HASADirectingTheory.lean) · [`ParallelEKITheory.lean`](adversarial_self_abstractor/proofs/ParallelEKITheory.lean)

---

## 1. Machine-Scannable Provenance & Executive Verdict

```yaml
mission: "Hierarchical Adversarial Self-Abstraction (H-ASA)"
repository: jutaipal/self-abstracting-networks
branch: h-asa-recursive-director
main_branch_modified: false
unified_api_branch_modified: false
seed: 2026
paid_api_spend_usd: 0.0
lean4_verification:
  compiler: "Lean 4.16.0 (zero external dependencies, zero sorry)"
  directing_theory: "adversarial_self_abstractor/proofs/HASADirectingTheory.lean (8/8 verified)"
  parallel_eki_theory: "adversarial_self_abstractor/proofs/ParallelEKITheory.lean (10/10 verified)"
raw_results_json:
  synthetic_2x2_falsification: "results/hasa_2x2_synthetic_falsification.json"
  megascale_retrospective: "results/hasa_megascale_retrospective_benchmark.json"
novelty_or_breakthrough_claims: false
```

### Direct Answers to the Mission Questions
1. **Can H-ASA learn when and how to make discovery interventions itself (replacing human prompts on fresh tasks)?**
   - **Yes — on 120 fresh, unseen synthetic tasks across 6 unfamiliar families with completely renamed opaque tools (`opaque_tool_0..4`) and ZERO hints (`C_hasa_neutral`):**
     - Beats matched-catalogue flat neutral search (`A`): `MAE 1.0365 → 0.5931` (**`A − C = +0.4434 ± 0.0499`, 95% CI `[+0.353, +0.543]`**), Net Utility **`+0.3372 → +0.8270` (`+0.4899 ± 0.0487`, `100%` paired win rate)**, Catastrophic Error Rate **`11.27% → 4.73%`**, at `29%` lower action cost (`1.42` vs `2.00`) and `2.6×` faster wall time.
     - Matches human-prompted flat search (`B`) in MAE (`0.5931` vs `0.5945`; `B − C = +0.0014 ± 0.0047`) and beats `B` in Net Utility (**`C − B = +0.0193 ± 0.0056`, 95% CI `[+0.0083, +0.0298]`, `83.3%` paired wins**).
     - Human-hint dependence drops from **`A − B = +0.4420` MAE** in flat search down to **`C − D = +0.0031` MAE** in H-ASA.
2. **Does hierarchy beat access, ensembling, fixed heuristics, random routing, and recover from misleading human advice?**
   - **Yes across every control (same 5-tool catalogue, same `budget_units = 2.1`, same `Tier0Gatekeeper`):**
     - Pure access alone (`A0 → A`) gives `+0.1289 ± 0.0547` MAE; hierarchy adds `+0.4434 ± 0.0499` on top.
     - Beats `FixedHeuristic` (`MAE 0.9571`, `NetUtil +0.4670`) by **`+0.3639 ± 0.0506` MAE** and **`V_learned = +0.3600 ± 0.0489` Net Utility**, empirically confirming Astra's hidden-sign $Z$ vs. pure-noise critique!
     - Beats `JointRefitAll` (`MAE 0.9542`, `NetUtil +0.4595`, `35.0` bits) by **`+0.3610 ± 0.0533` MAE** at `2.4×` lower description length (`14.8` vs `35.0` bits).
     - Under **misleading/shuffled human hints**, flat prompted search collapses (`B_shuffled_hint` `MAE 1.1890`, `NetUtil +0.2297`), while H-ASA recovers (`D_shuffled_hint` `MAE 0.6155`, `NetUtil +0.7930`, **`+0.5633 ± 0.0534`** advantage, `91.7%` paired wins).
3. **Does the learned Director transfer to retrospective real protein stability clusters (completely untouched during training)?**
   - **In-domain cluster transfer (`6` disjoint train clusters → `7` completely untouched test clusters, `12` proteins, `36` tasks): YES.**
     - `C_hasa_cluster_transfer` (`14.5` bits, zero hints, opaque renamed tools) achieves **`MAE 0.6423`, `NetUtil +0.0810`, `Cost 0.52`**, beating flat `A` (`+0.0116`, `Cost 2.00`, **`+0.0694 ± 0.0056`, `100%` wins**), human-prompted flat `B` (`+0.0473`, `Cost 1.33`, **`+0.0337 ± 0.0049`**), `JointRefitAll` (`+0.0350`), and `FixedHeuristic` (`-0.0394`), while stopping at **`0.00` cost** on real-structure null-noise controls and **`0.37` cost** on decoy-only controls!
   - **Zero-shot cross-domain transfer (`C_hasa_synth_zeroshot`, trained ONLY on synthetic tasks, zero MegaScale data): PARTIAL / HONEST BOUNDARY.**
     - Beats flat `A` (`+0.0268` vs `+0.0116`, **`+0.0152 ± 0.0032`**) and `FixedHeuristic` (`-0.0394`) zero-shot on untouched proteins, **yet trails `C_hasa_cluster_transfer` (`+0.0268` vs `+0.0810`)** because raw unnormalized MAE targets differ in scale between synthetic (`MAE ~ 1.5`) and protein kcal/mol (`MAE ~ 0.4`), shifting the Director's stopping threshold.

---

## 2. Critical Lean 4 Finite-Resource Directing Theory (`HASADirectingTheory.lean`)

Addressing the design review's critique that `ParallelEKITheory.lean` Theorem 10 established union coverage by construction, [`HASADirectingTheory.lean`](adversarial_self_abstractor/proofs/HASADirectingTheory.lean) proves `8/8` non-trivial finite-resource theorems (zero `sorry`, standard axioms only):

| # | Theorem | Result |
|---:|---|---|
| 1 | `ideal_value_of_directing_nonneg` | $V = \sum_d w(d)\max_a G(d, a) - \max_a \sum_d w(d) G(d, a) \ge 0$. |
| 2 | `value_of_directing_zero_when_single_action_dominates` | If one fixed action $a^*$ dominates every diagnostic state, $V = 0$ and ANY overhead $c_{\text{dir}} > 0$ makes hierarchy **strictly worse** than $a^*$. |
| 3 | `learned_director_finite_resource_threshold` | Exact identity $\text{net}(\pi) - \text{net}(\text{best\_fixed}) = V - \varepsilon(\pi) - c_{\text{dir}}$: hierarchy wins **iff** $c_{\text{dir}} + \varepsilon(\pi) < V$. |
| 4 | `stop_action_protects_against_noise_loss` | Feasible `stop` ($G = 0$) guarantees nonnegative optimal value vs. strictly negative fixed intervention on noise. |
| 5 | `fixed_X_critic_indistinguishable_worlds` | Astra's hidden-sign $Z$ World 1 (`Y = Z`) vs. World 2 (`Y ⊥ (X,Z)`) have **identical `(X, Y)` marginals** (`= 2` for all `(x,y)`), so EVERY `(X,Y)`-only critic outputs the exact same action in both worlds. |
| 6 | `matched_decoy_probe_separates_hidden_Z_from_noise` | Probing $Z$ vs. a matched decoy gives signed agreement `+8` in World 1 vs. `0` in World 2. |
| 7 | `scalar_collapse_drops_pareto_specialist` | Single-scalar MAE or CatRes selection drops a Pareto-optimal specialist when objectives trade off. |
| 8 | `leave_one_out_pruning_strictly_lowers_mdl` | Removing deadweight ($R_{\text{without}} \le R_{\text{with}}, L_{\text{without}} < L_{\text{with}}$) strictly lowers Two-Part MDL. |

---

## 3. Architecture Implemented (`san/hasa/`) — Strictly External to Inner ASA

| Module | Role |
|---|---|
| `san/hasa/director.py` | `SelfAbstractingDirector` (explicit Kraft/CV symbolic action-value rules $\hat{G}_a(D)$ over 16 tool-name-invariant diagnostics + `freeze()` + human-hint ingestion) & `DirectorCritic` (wasted-effort / overlooked-source adversarial reweighting `w_adv`). |
| `san/hasa/specialists.py` | `MatchedDecoyRepresentationSpecialist` (permuted matched-decoy probe + pairwise suppressor probe + convex/contrast fusion + F31 echo pruning), `FormulationSpecialist` (nonlinear link, affine/group debias, symmetry hook), and `ParetoParentConsolidator` (2-fold CV LOO ablation + `{best_accuracy, best_interpretable, best_catastrophic_resistance}` portfolio). |
| `san/hasa/recursive_runner.py` | Budget-matched multi-arm harness (`A0`, `A`, `B`, `C`, `D`, `FixedHeuristic`, `RandomRouting`, `JointRefitAll`, `B_shuffled_hint`, `D_shuffled_hint`) + counterfactual experience collector strictly on `val_confirm` (zero `X_test` leakage). |

---

## 4. Quantitative Scoreboards

### 4.1 Synthetic 2×2 Falsification (`120` Unseen Renamed-Tool Tasks, 6 Families, `budget = 2.1`)

| Arm | Test MAE ± SE | Net Utility ± SE | Cat Rate (`>2`) | Mean Cost | Bits | Wall (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `A0_restricted_flat` (access control) | 1.1654 ± 0.0590 | +0.2203 ± 0.0531 | 14.51% | 1.85 | 11.3 | 16.4 |
| `A_flat_neutral` (full cat, 0 hint) | 1.0365 ± 0.0567 | +0.3372 ± 0.0619 | 11.27% | 2.00 | 14.3 | 25.1 |
| `B_flat_hint` (full cat, +hint) | 0.5945 ± 0.0506 | +0.8078 ± 0.0476 | 4.74% | 1.64 | 14.2 | 16.2 |
| **`C_hasa_neutral` (frozen H-ASA, 0 hint!)** | **0.5931 ± 0.0504** | **+0.8270 ± 0.0492** | **4.73%** | **1.42** | **14.8** | **9.4** |
| **`D_hasa_hint` (frozen H-ASA, +hint)** | **0.5900 ± 0.0501** | **+0.8387 ± 0.0495** | **4.65%** | **1.31** | **14.5** | **8.2** |
| `FixedHeuristic` (fixed $r_{\text{BB}}$ rule) | 0.9571 ± 0.0630 | +0.4670 ± 0.0588 | 11.47% | 1.37 | 14.3 | 13.7 |
| `RandomRouting` | 1.2330 ± 0.0540 | +0.2008 ± 0.0475 | 14.93% | 1.25 | 12.0 | 13.4 |
| `JointRefitAll` (flat all-catalogue) | 0.9542 ± 0.0566 | +0.4595 ± 0.0578 | 9.38% | 1.50 | 35.0 | 1.6 |
| `B_shuffled_hint` (misleading hint) | 1.1890 ± 0.0540 | +0.2297 ± 0.0544 | 13.76% | 1.44 | 11.0 | 13.4 |
| **`D_shuffled_hint` (H-ASA, misleading)** | **0.6155 ± 0.0532** | **+0.7930 ± 0.0520** | **5.39%** | **1.56** | **14.1** | **9.6** |

### 4.2 Retrospective MegaScale Untouched-Cluster Benchmark (`7` Untouched Clusters, `12` Proteins, `36` Tasks)

| Arm | Overall MAE | Overall NetUtil | Overall Cost | `RealFull` MAE (Cost) | `DecoyOnly` Cost | `NullNoise` Cost (Util) |
|---|---:|---:|---:|---:|---:|---:|
| `A0_restricted_flat` | 0.7442 | -0.0740 | 1.85 | 0.678 (1.85) | 1.85 | 1.85 (-0.074) |
| `A_flat_neutral` | 0.6526 | +0.0116 | 2.00 | 0.404 (2.00) | 2.00 | 2.00 (-0.080) |
| `B_flat_hint` | 0.6436 | +0.0473 | 1.33 | 0.377 (2.00) | 2.00 | 0.00 (+0.000) |
| `C_hasa_synth_zeroshot` (0 protein train!) | 0.6509 | +0.0268 | 1.66 | 0.399 (1.83) | 1.92 | 1.24 (-0.050) |
| **`C_hasa_cluster_transfer` (0 hint!)** | **0.6423** | **+0.0810** | **0.52** | **0.373 (1.20)** | **0.37** | **0.00 (+0.000)** |
| `D_hasa_hint` | 0.6436 | +0.0797 | 0.52 | 0.377 (1.20) | 0.37 | 0.00 (+0.000) |
| `FixedHeuristic` | 0.7442 | -0.0394 | 0.99 | 0.678 (0.92) | 1.00 | 1.04 (-0.042) |
| `JointRefitAll` | 0.6492 | +0.0350 | 1.50 | 0.393 (1.50) | 1.50 | 1.50 (-0.060) |
| `B_shuffled_hint` | 0.7240 | -0.0441 | 1.61 | 0.618 (1.57) | 1.30 | 1.96 (-0.079) |
| `D_shuffled_hint` | 0.6436 | +0.0686 | 0.80 | 0.377 (1.20) | 0.78 | 0.42 (-0.017) |

---

## 5. Honest Negative Findings & Open Walls
1. **Cross-domain target-scale mismatch (`C_hasa_synth_zeroshot` vs. `C_hasa_cluster_transfer`):** Because raw MAE gains are scale-dependent (`~1.5` in synthetic units vs. `~0.3` kcal/mol in MegaScale), a Director trained purely on synthetic units over-intervenes on MegaScale `DecoyOnly`/`NullNoise` (`cost 1.92/1.24` vs `0.37/0.00`). **Next unlock:** normalize Director target gains by `std(y_screen)` (dimensionless $\Delta\text{MAE} / \sigma_y$) and express action cost in dimensionless units!
2. **Pure-noise probe floor on synthetic World 2:** On `unseen_pure_noise_paired` (identical `(X, Y)` to `unseen_hidden_sign_Z`), unaided `C` spends `0.625` cost (`NetUtil -0.050`) vs. oracle hint `B`'s `0.000` (`+0.000`) — confirming Lean Theorems 5 & 6 that any information-theoretically blind agent must pay at least the cheap decoy probe cost (`0.20`) before confirming pure noise.
3. **Retrospective MegaScale scope:** The MegaScale retrospective test uses mutations within untouched clusters (splitting each protein's mutations into screen/confirm/test) rather than retraining foundation models from scratch — so it isolates *directing over pretrained tools*, not zero-label de novo protein generalization.

## 6. Deterministic Reproduction Commands
```bash
export PATH="$HOME/.elan/bin:$PATH"
lean adversarial_self_abstractor/proofs/HASADirectingTheory.lean
lean adversarial_self_abstractor/proofs/ParallelEKITheory.lean
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 pytest -q tests/ inference_self_abstraction/test_itsa.py test_unified_self_abstractor_api.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 experiments/run_hasa_2x2_synthetic_benchmark.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 experiments/run_hasa_megascale_retrospective.py
python3 experiments/generate_hasa_falsification_figures.py
python3 experiments/build_hasa_pdf_report.py
```
