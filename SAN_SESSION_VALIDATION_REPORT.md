# Multi-Round Interactive & Autonomous SAN (`san.session` + `san.advisers`) — Architectural Assessment & Validation Report

> **Branch:** `unified-self-abstractor-api` (`main` intentionally unchanged pending independent review)  
> **New Packages:** [`san/advisers/`](san/advisers/) · [`san/session/`](san/session/)  
> **Tests:** [`tests/test_san_session_and_advisers.py`](tests/test_san_session_and_advisers.py)  
> **Benchmark Script & Saved Results:** [`experiments/validate_san_session_advisers.py`](experiments/validate_san_session_advisers.py) · [`results/san_session_adviser_validation.json`](results/san_session_adviser_validation.json)

---

## 1. Brief Architectural Assessment & Correctness Fixes Completed First

Before building persistent multi-round sessions and adviser interfaces, we audited the existing `san/` package (`unified-self-abstractor-api@d224ce1`) and fixed five concrete correctness issues:

1. **`UniversalVilleSwitch` exact first-crossing & query purity ([`san/guards/shift.py`](san/guards/shift.py)):** Previously, `hard_ville_triggered(alpha)` mutated a shared `ever_triggered_at_` attribute with `max_log_martingale_step_` (peak step rather than first-crossing step, and querying one `alpha` polluted later queries at other `alpha` values). Replaced with a monotone $O(\log t)$ running-max ladder + pure `first_crossing_step(alpha)` and strictly read-only `hard_ville_triggered(alpha)`.
2. **`HierarchicalTriPermissionITSA` threshold parity & rollback ([`san/itsa/hierarchical.py`](san/itsa/hierarchical.py)):** Aligned wrapper defaults (`tau_inv_bits=3.0`, `tau_ret_bits=7.0`, `tau_pred_bits=12.0`, `min_confirm_hits=12`, `tau_confirm_bits=10.0`, `kalman_q=0.015`) with the verified upstream `e1d3d0d` implementation, and fixed `checkpoint()`/`rollback()` to restore `_pending_obs` cleanly (applied to [`san/itsa/dynamic.py`](san/itsa/dynamic.py) as well).
3. **`GenerativeASA` & `PredictiveASA` rollback parity ([`san/asa/generative.py`](san/asa/generative.py), [`san/asa/predictive.py`](san/asa/predictive.py)):** Extended `checkpoint()`/`rollback()` to restore `revision_history_`, `ase_result_`, `hybrid_info_`, and `_fit_result` alongside model state so rolled-back revisions do not pollute history.
4. **`evaluate_predictor_f45` binary logit-vs-probability guard ([`san/eval/metrics.py`](san/eval/metrics.py)):** Raises `ValueError` when binary task inputs fall outside `[0, 1]` instead of silently clipping raw logits to `{0, 1}`.
5. **Zero-heavy-dependency preservation:** Verified via isolated subprocess check that `import san, san.advisers, san.session` imports **zero** `torch`, `scipy`, `optuna`, `ortools`, or `autoseed_graph` modules.

---

## 2. Design of `san.advisers` and `san.session`

### 2.1 Common Adviser Protocol (`san.advisers`)
- **Explicit 5-Category Role Separation:** Every `Advice` object declares one of `propose_knowledge`, `invent_representation`, `adjust_strategy`, `request_evidence`, or `pause_or_rollback`.
- **Zero Arbitrary Code Execution:** `validate_advice_safety()` restricts actions to allow-listed declarative specs (`propose_feature`, `propose_eki_candidate`, `update_prior`, `update_strategy`, `suggest_observations`, `request_diagnostic`, `pause`, `rollback`), verifies strict JSON serializability and feature index bounds, and blocks callables and code-injection strings (`eval(`, `exec(`, `__import__`, `lambda `, etc.).
- **Optional Built-in Adapters:**
  - `AlgorithmicAdviser` (stateless, deterministic residual/correlation/stall adviser),
  - `OptunaStrategyAdviser` (true `ask`/`tell` over search strategy using optional `optuna`, with deterministic UCB ask/tell fallback when `optuna` is absent),
  - `CPSATCombinatorialAdviser` (disjoint complexity-bounded subset solver using optional OR-Tools CP-SAT, with deterministic exact branch-and-bound fallback when `ortools` is absent),
  - `LLMAdviser` with zero-cost `MockLLMProvider` (`helpful` / `misleading` / `code_inject`) and pure-stdlib `OpenAICompatibleHTTPProvider` guarded by `AdviserBudget(max_cost_usd=0.0)` default financial cap,
  - `HumanAdviser` (asynchronous file-exchange consultation suspending the session in `status="AWAITING_HUMAN"` until a JSON response arrives),
  - `CompositeAdviser` (budget-routed multi-adviser composition forwarding `observe_outcome` ask/tell feedback).

### 2.2 Persistent Multi-Round Session (`san.session.SANSession`)
- **Lifecycle:** `step()`, `run()`, Optuna-style `ask()`/`tell()`, `inspect()`, `formulate_questions(X_pool=...)`, `intervene()`, `update_strategy()`, `update_prior()`, `add_eki_candidates()`, `pause()`/`resume()`, named `checkpoint()`/`rollback()` (preserving failed interventions in `intervention_log`), and pure-JSON `save()`/`SANSession.load()` (zero `pickle`) with exact NumPy RNG `bit_generator.state` restoration.
- **Scientific Integrity & Anti-Adaptive Validation Leakage:**
  - `X_val, y_val` is split deterministically into `val_screen` (`65%`, used for screening, diagnostics, and adviser ask/tell feedback) and `val_confirm` (`35%`, NEVER exposed to advisers).
  - Acceptance requires: (1) improvement on `val_screen`, (2) full-val Two-Part MDL clearing the cumulative anytime Telescoping Kraft surcharge `kraft_selection_bits(n_tested, round_idx, alpha)` over ALL autonomous + adviser candidates tested in that round, AND (3) independent NLL & RMSE confirmation on `val_confirm`.
  - Untouched test data is never stored in `SANSession` or seen by advisers (`evaluate_test(X_test, y_test)` is read-only).

---

## 3. Matched-Budget Validation Results (5 Seeds, Untouched Test Set)

**Task:** Composite 12-feature benchmark combining three discovery barriers — correlated pair `(x0, x1)` at `r = 0.96` with decisive contrast `12*(x0-x1)/2`, hidden 3-way parity `2.2*xor3(2,3,4)` (zero 1-way/2-way signal), and rare conjunction `2.4*pair_and(5,6)` — plus 5 pure-noise distractor columns (`x7..x11`).  
**Matched Budget:** `max_rounds = 6`, `max_total_candidates = 140`, `max_adviser_cost_usd = $0.00`.

| Arm (5-Seed Mean) | Untouched Test `R²` | Test RMSE | Rare RMSE | CatErr (`\|e\|>1.5`) | Recovered (/3) | Noise FP | Cands Tested | Wall (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Autonomous_Order1` | `0.3480 ± 0.194` | `2.653` | `3.050` | `74.3%` | `0.80` | `0` | `54.0` | `20.7` |
| `Autonomous_WideOrder2` (`order=2, warp=4`) | `0.3913 ± 0.222` | `2.548` | `2.724` | `81.7%` | `1.20` | `0` | `131.2` | `36.1` |
| `Algorithmic_Advised` | `0.8364 ± 0.257` | `1.036` | `1.033` | `11.8%` | `2.00` | `0` | `75.0` | `28.2` |
| `Optuna_CPSAT_Advised` | `0.9686 ± 0.017` | `0.556` | `0.548` | `0.2%` | `2.40` | `0` | `140.0` | `42.4` |
| `MockLLM_Helpful` (`$0.00` mock) | `0.9888 ± 0.001` | `0.351` | `0.366` | `0.0%` | `3.00` | `0` | `70.0` | `28.7` |
| `Human_Async_Correct` (JSON suspend/resume) | `0.9228 ± 0.132` | `0.670` | `0.675` | `9.7%` | `2.80` | `0` | `103.2` | `63.0` |
| `Deliberately_Misled` (`MockLLM misleading`) | `0.3480 ± 0.194` | `2.653` | `3.050` | `74.3%` | `0.80` | `0` | `60.6` | `23.4` |

### Null, Security, Continuation & Honest Limitations Audit
- **Pure-Null False Discovery Audit (5 pure-noise seeds):** `Autonomous_Order1` = **`0/5`** false discoveries; `Deliberately_Misled` = **`0/5`** false discoveries.
- **Arbitrary Code-Injection Blocking (`MockLLMProvider(mode="code_inject")`):** **`100%`** (`5/5`) hard-blocked by `validate_advice_safety()` and preserved in `intervention_log` (`decision="safety_blocked"`).
- **Exact Continuation & Rollback:** Verified bit-for-bit identical predictions, active features, and cumulative candidate counts across `pause()` → pure-JSON `save()` → `SANSession.load()` → `resume()`.
- **Honest Order-Sensitivity Finding (`Human_Async_Correct`, `2.80/3` vs `MockLLM_Helpful 3.00/3`):** On 1 of 5 seeds, proposing `corr_diff(0, 1)` on Round 1 *before* larger residual terms (`xor3(2,3,4)`, `pair_and(5,6)`) were explained caused its Round-1 confirmation gain to fall short of the `val_confirm` Kraft margin under elevated background variance, marking it rejected — demonstrating that the independent gate is genuinely non-rubber-stamping and highlighting a natural follow-up for specialist advisers (re-testing deferred domain priors after variance-reducing terms are accepted).
- **Scope Boundary:** This work establishes the shared session and adviser infrastructure (`san.session`, `san.advisers`) with deterministic local fallbacks (`optuna` and `ortools` were not installed in this environment). Live paid LLM API benchmarking and domain-specific specialist adviser algorithms remain separate research tracks.

---

## 4. Mission 1 Repair Audit: Permutation Equivariance, Validation Isolation, Expenditure & Rollback Integrity

Following independent review, we audited and repaired four structural defects in `san.session` and `san.advisers`:

1. **Eliminated Feature-Order Dependence (`0.989 → 0.387` under column rotation -> `max_drift = 0.000000`):**
   - Replaced hardcoded column prefixes (`[:14]`, `[:8]`, `[:7]`) and marginal-only pair pre-filtering (`lin_scores[:8]`) with **vectorized, strictly permutation-equivariant interaction screens** (`_screen_interactions_equivariant`): exact vectorized all-pairs screens (`pair_prod`, `pair_and`, `xor2`, `corr_diff`) across up to `d ≤ 96` columns and exact **conditioned 2nd-moment parity matrices** $\Delta H^{(k)}_{ij} = \frac{1}{N} \sum_n r_n s_{ni} s_{nj} s_{nk}$ across ALL $\binom{d}{3}$ triples for `d ≤ 80` (zero marginal predictive power required!). Canonicalized feature indices (`sorted(indices)`) and score-merged pairs+triples in `AlgorithmicAdviser` so high-dimensional pairs cannot starve 3-way parity proposals.
   - **Verified across 5 seeds × 5 permutations** (`identity`, `rotate+5`, `reversed`, `rand1`, `rand2`): **`max_drift = 0.000000`** across all 5 arms (`Autonomous_Order3`, `Algorithmic_Advised`, `Optuna_CPSAT_Advised`, `MockLLM_Helpful`, `Human_Async_Correct` all achieve `Test R² = 0.9888 ± 0.001, Rec = 3.00/3, CatErr = 0.0%, NoiseFP = 0`).
   - **High-dimensional distractor + zero-marginal tail stress** (placing correlated contrast & 3-XOR at the very last columns `[d-5..d-1]`): `d = 24` (`R² = 0.9884, 83ms`), `d = 48` (`R² = 0.9871, 170ms`), `d = 64` (`R² = 0.9876, corr_diff=True, xor3=True, 271ms`).
   - **Remaining limitation explicitly noted:** For pure zero-marginal $k \ge 3$ parity above `d > 80`, bounded linear-algebra screening cannot exhaust $\binom{d}{3}$ without a nonlinear residual critic (e.g., neural `r_BB` / `FluidWormhole` critic as used in Mission 2).
2. **Strict `val_confirm` Isolation:** Removed `val_confirm_mdl_bits`, `val_confirm_rmse`, and `val_all_mdl_bits` from `SANSession.inspect()` and adviser contexts; acceptance now evaluates ONLY the single top `val_screen` candidate ($K_{\text{out}} = 1$) on untouched `val_confirm` via exact Law-2 telescoping Kraft (`kraft_warp_margin_bits`), achieving **`0/20 (0.0%)` pure-null FWER** (`d = 16`, `AlgorithmicAdviser`).
3. **Monotone Expenditure & Rollback Integrity:** `CompositeAdviser` tracks incremental shadow budgets and reports exact `calls_consumed`; `AWAITING_HUMAN` no longer double-charges calls; manual `submit_advice()` records spend; `rollback()` NEVER decreases `cumulative_candidates_tested`, `budget.{rounds_used, wall_used, candidates_used}`, `adviser_budget.{calls_used, wall_used, cost_usd_used, tokens_used}`, or the monotonic `_kraft_eval_step` counter; advice-triggered `rollback` inside `step()` returns cleanly without ghost execution.

Reproduce Mission 1 verification: `python3 experiments/verify_mission1_permutation_and_integrity.py` ([`results/mission1_permutation_and_integrity_audit.json`](results/mission1_permutation_and_integrity_audit.json)) and `pytest -v tests/test_san_session_and_advisers.py` (`8/8` passing).
