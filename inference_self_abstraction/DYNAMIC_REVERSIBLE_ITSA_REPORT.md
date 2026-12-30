# Dynamic & Reversible Inference-Time Self-Abstraction: Counterexample Diagnosis, Three-Tier Theory, and 6-Regime Benchmark

**Branch:** `inference-time-self-abstraction`  
**Date:** 2026-12-30  
**Artifacts:**
- Machine-checked Lean 4.37.1 theory (+12 new theorems, **87 total** across 5 Lean files, `EXIT=0`, zero `sorry`, zero warnings, standard axioms only): [`proofs/ReversibleDynamicAbstraction.lean`](proofs/ReversibleDynamicAbstraction.lean) ([verification log](proofs/VERIFICATION_LOG_REVERSIBLE_DYNAMIC.txt))
- New modular architecture: [`dynamic_reversible_itsa.py`](dynamic_reversible_itsa.py) (`DynamicReversibleITSA`, `CompetingHypothesisGroup`, `LearnedComputeAllocator`)
- 6-regime strictly causal benchmark & results: [`benchmark_dynamic_reversible_itsa.py`](benchmark_dynamic_reversible_itsa.py) · [`runs/dynamic_reversible_itsa/dynamic_reversible_itsa_results.json`](runs/dynamic_reversible_itsa/dynamic_reversible_itsa_results.json)
- Visually verified 300-DPI 6-panel figure: [`figures/dynamic_reversible_itsa.png`](figures/dynamic_reversible_itsa.png) ([PDF](figures/dynamic_reversible_itsa.pdf))

---

## 1. Root-Cause Diagnosis of the Counterexample (Why Previously Useful Modifications Become Actively Harmful)

Auditing our prior [`itsa_engine.py`](itsa_engine.py) (`InferenceTimeSelfAbstractor`) and `UniversalVilleSwitch` exposes **both** an implementation defect and a **deeper general limitation**:

1. **Implementation Defect in `itsa_engine.py`:**
   - `_prune_stale_edits` (lines 473–505) exits immediately when `len(active) <= 1` and is invoked *only* inside `if best_ed is not None:` after a brand-new edit is promoted—and `_joint_refit_promoted` is likewise never called without a new promotion. Thus a single previously useful edit stays **frozen forever** at its obsolete weight once the mechanism disappears or reverses.
   - Similarly, `UniversalVilleSwitch.hard_ville_triggered()` latches `ever_triggered_at_` as a one-way ratchet.
2. **General Architectural Limitation (Theorem 1 & 2, `cumulative_demotion_linear_hysteresis_lb`):**
   - Even if pruning and refitting *were* run on every step over all accumulated history (`seen_X, seen_y`), **any** cumulative-evidence demotion rule suffers a **linearly growing harmful hysteresis lag** $\Delta t_{\mathrm{harm}} \ge (T \cdot D_{\mathrm{on}} - \tau) / D_{\mathrm{off}} = \Omega(T)$: the longer a modification was previously useful ($T$), the longer it actively poisons predictions after it breaks!
3. **Exact Theoretical Cure (Theorem 3 & 4, `zero_backlog_cusum_fires_in_constant_steps`):**
   - Attaching a **zero-initialized, reflected reverse Page-CUSUM self-audit** ($C_t^{\mathrm{dis}}, C_t^{\mathrm{rev}}$ starting at `0` with $\max(0, \cdot)$ reflection — zero backlog from prior tenure $T$) to every `ACTIVE` edit bounds post-breakage harm at **$\lceil \tau_{\mathrm{rev}} / D_{\mathrm{off}} \rceil = O(1)$ steps**, completely independent of $T$.

---

## 2. Three Knowledge Tiers: Information Requirements & Fundamental Unknowability

| Tier | Role | Information Required | What Is Fundamentally Unknowable | Mechanism in `DynamicReversibleITSA` |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 0: Temporary Inference (Ephemeral)** | Per-instance de-abstraction, selective Tier-1 compute, transient exception handling (zero state mutation) | Input $x_t$ geometry, structural clash $S_{\mathrm{clash}}(x_t)$, SignedAutoseed craters, Version-Space disagreement $\mathrm{Var}_{\mathcal{V}}$ | **Pure label/mechanism reversals with invariant $P(x)$** (`label_only_shift_unknowable_pre_label`, Theorem 9): no pre-label detector can separate them better than chance! | `LearnedComputeAllocator` + `ZeroLabelCollisionRouter` + ephemeral `sigma_hat` expansion |
| **Tier 1: Episode-Specific Learning (`ACTIVE` + Version Space)** | Discover hidden mechanisms, maintain competing interpretations, revert/flip broken edits | Strictly causal feedback $(x_\tau, y_\tau)$ exceeding the Shannon-Ville horizon $\lceil \tau / D_{\mathrm{KL}} \rceil$; discriminating covariates for tied hypotheses | Shifts weaker than $\tau / m$ within episode length $m$; confounded hypotheses prior to discriminating inputs | Guarded sliding-window Kraft + `CompetingHypothesisGroup` BMA + **Zero-Backlog Reverse Page-CUSUM** + **Blind-Adversary Fluid Wormhole Invention** |
| **Tier 2: Persistent Consolidated Knowledge (`DORMANT` Library)** | Amortize recurring discoveries across episodes without carrying obsolete assumptions | Cross-episode recurrence ($R_{\mathrm{ep}} \ge 2$) | Which dormant mechanism will activate in a fresh episode before observing context or feedback | `start_new_episode()` suspends all active edits to `DORMANT` (`0` default harm); reflected revival CUSUM revives familiar/reversed mechanisms in $\sim \log_2 K_{\mathrm{dorm}}$ bits |

---

## 3. Six-Regime Strictly Causal Benchmark Results

![Dynamic and Reversible ITSA 6-Regime Results](figures/dynamic_reversible_itsa.png)

### Exp 1 — Counterexample: Disappearing & Reversing Modifications ($T \in \{100, 400, 1200\}$)

| Change & Prior Tenure $T$ | `Static_Base` Post-Aff RMSE | `Legacy_ITSA_Full` Post-Aff RMSE | `SlidingWindow_RLS` Post-Aff RMSE | **`DynamicReversible_ITSA` Post-Aff RMSE** | `DynamicRev` Latency / CatErr / Anchor Drift |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Disappear ($T = 100$) | `0.46` | `1.39` | `0.74` | **`0.66`** | `0` steps / `1.2%` / `0.114` |
| Disappear ($T = 400$) | `0.48` | `1.96` | `0.79` | **`0.53`** | `0` steps / `0.4%` / `0.000` |
| Disappear ($T = 1200$) | `0.43` | **`2.41`** | `19.32` (blow-up) | **`0.55`** | `1` step / `0.4%` / `0.000` |
| Reverse ($T = 100$) | `2.61` | `2.93` | `1.31` | **`0.65`** | `4` steps / `0.8%` / `0.000` |
| Reverse ($T = 400$) | `2.65` | `4.17` | `1.36` | **`0.79`** | `2` steps / `0.4%` / `0.000` |
| Reverse ($T = 1200$) | `2.52` | **`4.79`** | `80.58` (blow-up) | **`0.74`** (`6.5×` < Legacy) | **`1` step / `0.8%` / `0.000`** |

### Exp 2 — 3-Way Disambiguation + 50× Pure Stationary Nulls
- **12-Step Transient Outlier Burst:** **`0` false persistent promotions**, **`0.0000` post-burst drift** (vs. `SlidingWindow_RLS = 0.7947`).
- **Hidden Sparse Mechanism (`and_6_7`):** **`late_rare_RMSE = 0.467`** (noise floor `0.45`), **`0.0000` anchor drift** (vs. `RLS = 0.882`, drift `0.7819`).
- **Global Regime Shift (`+1.8`):** cuts late RMSE `1.855 → 0.759` (`['regime_offset']`).
- **50× Pure Stationary Null:** **`0.0%` FWER (`0/50`), `0.0000` drift** (vs. `RLS = 0.2540`).

### Exp 3 — Competing Interpretations Under Confounded Prefix (`10` seeds)
- When `and(5, 6)` and `and(5, 7)` are identically confounded for $t < 160$ and separated at $t \ge 160$:
  - `Greedy Premature Collapse`: discriminating-phase RMSE = `1.996`, **Catastrophic Error = `63.4%`**.
  - **`Version-Space DynamicReversibleITSA`:** discriminating-phase RMSE = **`0.802`**, **Catastrophic Error = `6.7%` (`9.5×` lower!)**, `100%` exact final recovery.

### Exp 4 — Blind-Adversary Representation Invention (Unknown 3-Variable XOR Grouping, `5` seeds)
- Target adds $2.4\,\mathrm{XOR}_3(x_2, x_5, x_9)$ (all 1-way & 2-way correlations are identically zero — invisible to base model AND fixed 1/2-way pool):
  - `Static_Base`: Late $R^2 = +0.1307$; `Legacy_ITSA_Full`: `+0.2304`; `SlidingWindow_RLS`: `-0.0510`.
  - **`DynamicReversible_ITSA`:** **`Late R² = +0.8854`**, inventing exact `XOR_3(2, 5, 9)` in **`80%` (`4/5`)** of seeds via transient Fluid Wormhole on the causal window, then **dropping the Fluid MLP** to return to economical **`0.442 ms/step`** execution.

### Exp 5 — 5-Episode Lifecycle (Familiar / Disappeared / Unfamiliar / Recurring / Reversed+Recurring)

| Episode | `Static` RMSE | `NaiveSticky` RMSE | `Fresh` RMSE (adapt $t$) | **`DynDormant` RMSE (adapt $t$)** | Active Mechanisms at End |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Ep1_MechA` (`+A`) | `1.700` | `0.803` | `0.803` (`t=39`) | **`0.803`** (`t=39`) | `and_4_5(+2.36)` |
| `Ep2_Null_Disappeared` (`0`) | `0.494` | **`1.188`** (harm!) | `0.494` (`—`) | **`0.494`** (`0` harm) | `[]` |
| `Ep3_MechB_Unfamiliar` (`+B`) | `1.647` | `1.519` | **`0.712`** (`t=39`) | `1.288` (`t=20`) | `and_6_7(+2.40)` |
| `Ep4_MechA_Recurs` (`+A`) | `1.629` | `1.032` | `0.850` (`t=49`) | **`0.594`** (**`t=12`, `4.1×` faster**) | `and_4_5(+2.71)` |
| `Ep5_RevA_Plus_RecB` (`-A+B`) | `1.807` | **`2.648`** (poison!) | `1.214` (`t=89`) | **`0.629`** (**`t=12`, `7.4×` faster**) | `and_4_5(-2.57), and_6_7(+2.55)` |

### Exp 6 — Learned Selective Compute Allocation (Actual Wall-Clock & Compute Cost)
- `Tier0_CrystalOnly` (`0%` Tier-1): RMSE = `1.534`, Hard-25% RMSE = `2.968`, CatErr = `23.4%`, `3.6 ms`.
- `MatchedCompute_Random25` (`26.4%` Tier-1): RMSE = `1.351`, Hard-25% RMSE = `2.591`, CatErr = `17.9%`, `10.2 ms`.
- **`LearnedSelectiveCompute25` (`25.2%` Tier-1):** **RMSE = `0.504`, Hard-25% RMSE = `0.693`, CatErr = `0.6%` (`30×` fewer catastrophic errors than matched random!), `96.4%` hard-stratum recall**, `25.5 ms` vs `31.1 ms` `AlwaysTier1` (`1.22×` wall-clock speedup on a tiny 96×96 NumPy matmul, `~4×` Tier-1 FLOP savings).

---

## 4. Unresolved Frontiers Preserved for Successor Models

1. **Unfamiliar-Episode Transient Dormant Collision (Exp 5 `Ep3`):** Even with `revival_hits >= 6`, a dormant mechanism (`and_4_5`) can briefly accumulate partial overlap with an unfamiliar active mechanism (`and_6_7`), delaying unfamiliar discovery (`RMSE 1.288 vs 0.712 Fresh`) before self-correcting to `and_6_7`. Joint conditional testing of dormant candidates against de novo residuals is the clean next fix.
2. **Non-Binary Continuous-Subspace / Unknown-Alignment Invention:** Exp 4 invented exact discrete 3-way XOR groupings (`4/5` seeds; 1 seed missed due to small 112-sample causal window). Extending blind-adversary invention to continuous unknown rotations/alignments ($U^\top x$) and real biological motif shifts during streaming inference remains open.
3. **Zero-Overhead Compiled Meta-Allocator:** On ultra-cheap microsecond Tier-1 models, Python meta-controller overhead eats into FLOP savings (`1.22×` wall-clock vs `3.97×` FLOP savings); C/Triton fusion or batch-vectorized routing is needed when Tier-1 latency is $< 0.1\text{ ms}$.
