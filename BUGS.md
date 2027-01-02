# SAN Bug & Engine-Gap Thread (`BUGS.md`)

> Canonical append-only bug ledger per [`AGENTS.md`](AGENTS.md). Every runtime crash, unwired primitive, contract mismatch, or numerical defect discovered during research is logged here immediately with exact `file:line` pointers, minimal reproducers, and required regression tests.

---

## `BUG-001` — `SANSession.step()` crashes on binary `{0, 1}` targets when ridge predictions exceed `[0, 1]`

- **Date:** 2026-12-30
- **Branch / Base Commit:** `san-cross-domain-pilot` (base `b6139ad`)
- **Severity:** `P0-Crash`
- **Status:** `FIXED` (on `san-red-plenty-bugfix`, verified 88/88 pytest + `default_invariance` green)
- **Fix Summary & Post-Fix Impact:** Added native pure-NumPy L2 Newton–Raphson logistic readout (`_fit_logistic_readout`) and exact Bernoulli-BCE NLL in bits (`_bernoulli_nll_bits`) inside `SANSession` when binary `{0, 1}` targets are detected (`_is_binary_target`), plus binary-aware `evaluate_test()` and `description_length()`.
  - `RP1_SPARC_DM_Dominated`: `CRASH` -> **`OK` (ID AUROC `0.942`, OOD `0.930`, 1 rule; beats `H0=0.922` & `KN=0.936`)**
  - `RP2_UCI_Chess_KRK_Draw`: `CRASH` -> **`OK` (ID AUROC `0.955`, OOD `0.955`, 2 rules; beats `H0=0.533` by +42.2 pts!)**
  - `RP3_SDSS_HighZ_Galaxies`: `CRASH` -> **`OK` (ID AUROC `0.849`, 3 rules)**
  - `go_b_minigo_win`: `CRASH` (0.640 workaround) -> **`OK` native `{0,1}` (ID AUROC `0.713`, OOD `0.686`, `NullFD=0`)**
- **Location:** `san/session/engine.py:1432-1435` (`SANSession.step` -> `evaluate_predictor_f45(..., task="auto")`) and `san/session/engine.py` (`SANSession.predict` / binary readout)
- **Minimal Reproducer:**
  ```python
  import numpy as np
  from san.session import SANSession, SessionBudget
  rng = np.random.default_rng(0)
  X = rng.normal(size=(400, 10))
  y = (X[:, 0] + X[:, 1] > 0).astype(float)  # binary {0.0, 1.0}
  sess = SANSession(X[:200], y[:200], X[200:], y[200:], budget=SessionBudget(max_rounds=6), seed=42)
  sess.run()  # Raises ValueError: Binary predictions must be probabilities in [0, 1]
  ```
- **Observed Symptom & Quantitative Impact:** On `go_b_minigo_win` (5×5 Mini-Go binary win prediction), linear ridge predictions reached `1.001`, causing `evaluate_predictor_f45(task="auto")` inside `SANSession.step()` to raise `ValueError: Binary predictions passed to evaluate_predictor_f45 must be probabilities in [0, 1] (got range [0.1458, 1.001])`.
- **Root Cause:** `SANSession` always fits unconstrained linear ridge regression and returns raw `Prediction(mean=mu)` without populating clipped `probs` or fitting a logistic readout for binary `{0, 1}` targets, yet `step()` passes `self` directly to `evaluate_predictor_f45` with `task="auto"`.
- **Temporary Workaround:** Experiment harness (`experiments/cross_domain_pilot/harness.py`) maps binary targets to `{-1.0, +1.0}` for `SANSession` feature discovery and fits a train-only logistic readout on the Kraft-selected basis.
- **Required Regression Test:** `tests/test_san_session_and_advisers.py::test_san_session_binary_01_targets_do_not_crash` verifying `SANSession.run()`, `predict()`, `evaluate_test()`, and `save()/load()` on binary `{0, 1}` targets with valid probabilities in `(0, 1)` and `0` false discoveries on permuted binary null.

---

## `BUG-002` — `square` and `abs_diff` are registered in `VALID_FEATURE_KINDS` & `eval_feature_spec` but never proposed autonomously by `SANSession`

- **Date:** 2026-12-30
- **Branch / Base Commit:** `san-cross-domain-pilot` (base `b6139ad`)
- **Severity:** `P1-Silent-Blindspot`
- **Status:** `FIXED` (on `san-red-plenty-bugfix`, verified 90/90 pytest + `default_invariance` green)
- **Fix Summary & Post-Fix Impact:** Wired permutation-equivariant univariate `square(x_j)` screening into `SANSession._propose_candidates()` and vectorized pairwise `abs_diff(x_i, x_j)` screening into `_screen_interactions_equivariant()`, strictly gated on `val_confirm` Kraft MDL (`NullFD = 0` across all null runs!). Also added an optional `feature_units` homogeneous-unit guard on `SANSession` (default `None` = no-op; persisted in JSON `save`/`load`, tested via `test_feature_units_prevents_cross_unit_abs_diff_and_persists`), preventing dimensionally meaningless `|x_i - x_j|` pairings when callers pass physical or board-axis units.
  - `qm_a_ising_gs` (blind): `ID RMSE 0.345 -> 0.082` (`R² 0.022 -> 0.945`, `r_BB 94.7% -> 1.0%`)
  - `chess_a_krk_depth` (blind, real UCI KRK, with board-axis `feature_units`): **`ID RMSE 1.904 -> 1.427` (beats MLP `1.545`!), `OOD RMSE 2.697 -> 1.869` (beats MLP `2.531` by 26%!)**, `r_BB 22.3% -> 5.8%`
  - `phys_a_mechanics` (blind): **`ID RMSE 0.423 -> 0.298`, `OOD RMSE 3.669 -> 2.476` (matches MLP `2.452`!), `r_BB 0.8% -> 0.00%`**
  - `astro_a_sdss_photoz` (blind, real SDSS, with magnitude `feature_units`): **`ID RMSE 0.026 -> 0.024` (beats H0 `0.025` & MLP `0.035`), `r_BB 3.3% -> 0.00%`**
  - `g3_galaxies_sparc_rar` (real SPARC, with physical `feature_units`): eliminated unphysical `abs_diff(log10_L36, Hubble_T)`, recovering clean `+0.657*log10_gbar + 0.081*f_bul*log10_L36` (`ID RMSE 0.1817`, `OOD 0.2714`, zero regression).
  - Galileo free-fall (blind): `RMSE 2.84 m -> 0.29 m` (0 mass terms)
- **Location:** `san/session/engine.py:1015-1065` (`SANSession._propose_candidates`) & `san/session/engine.py:390-515` (`_screen_interactions_equivariant`) vs. lines `67-69, 91, 119, 136` where `square` and `abs_diff` are implemented.
- **Minimal Reproducer:**
  ```python
  import numpy as np
  from san.session import SANSession, SessionBudget
  rng = np.random.default_rng(0)
  X = rng.uniform(-2.0, 2.0, size=(800, 6))
  y = -(X[:, 0]**2 + X[:, 1]**2) + rng.normal(0, 0.05, 800)  # pure even symmetry!
  sess = SANSession(X[:400], y[:400], X[400:], y[400:], strategy={"interaction_order": 2}, budget=SessionBudget(max_rounds=10), seed=42)
  sess.run()
  print("Active features:", [f.feature_id for f in sess.active_features])  # [] — complete blind spot!
  ```
- **Observed Symptom & Quantitative Impact:**
  - **6-Qubit Ising Hamiltonian (`qm_a_ising_gs`):** Blind `SANSession` selected `0.7` rules ($R^2 = 0.022$ vs. MLP $R^2 = 0.982$, `r_BB = 94.7%`). Injecting `square(x_j)` via `eki_candidates` jumped ID $R^2$ to **`0.945`** (`RMSE 0.345 -> 0.082`).
  - **Galileo Free-Fall ($d = \tfrac{1}{2}gt^2$):** Blind `SANSession` fit `linear(t)` only (`RMSE 2.84 m`); injecting `square(t)` achieved `RMSE 0.22 m` (noise floor `0.20 m`).
  - **Real UCI Chess KRK (`chess_a_krk_depth`):** Injecting `abs_diff` + `square` cut OOD RMSE `2.697 -> 2.143` (beating raw MLP `2.531`).
- **Root Cause:** `_propose_candidates()` ranks linear coordinates by `|corr(X_j, r)|` and `_screen_interactions_equivariant()` scans `pair_prod`, `pair_and`, `xor2`, `pos/neg_part_prod`, `corr_diff`, and `xor3`, completely omitting univariate `square(x_j)` (and `abs(x_j)`) as well as pairwise `abs_diff(x_i, x_j)`.
- **Temporary Workaround:** Phase 3 wall probes (`experiments/cross_domain_pilot/run_wall_probes.py`) passed `square`/`abs_diff` via `eki_candidates`.
- **Required Regression Test:** `tests/test_san_session_and_advisers.py` tests on (a) pure even quadratic `y = -x0^2 - x1^2` achieving $R^2 > 0.90$ autonomously with `prior=None`, (b) pure distance `y = |x0 - x1|` achieving $R^2 > 0.90$ autonomously, and (c) `0` false discoveries on permuted null + `test_unified_self_abstractor_api.py -k default_invariance` green.

---

## `BUG-003` — Missing continuous 1D piecewise-linear hinge (`hinge_pos` / `abs`) causes scale-break & strong-field OOD failure

- **Date:** 2026-12-30
- **Branch / Base Commit:** `san-cross-domain-pilot` (base `b6139ad`)
- **Severity:** `P2-Numeric/API`
- **Status:** `FIXED` (on `san-red-plenty-bugfix`, verified 90/90 pytest + `default_invariance` green)
- **Fix Summary & Post-Fix Impact:** Registered and wired `"abs"` (`|x_j|`) and `"hinge_pos"` (`max(0, x_j - q)` over train-only scale-invariant quantile knots `q25/q50/q75`) in `san/advisers/protocol.py` and `san/session/engine.py`.
  - `g4_unified_planets_to_galaxies` (blind, with marginality rule): autonomously discovered `+0.814*log10_gbar + 0.673*abs(log10_gbar)` (`ID RMSE 0.1403 -> 0.1352`; `SAN+SqH` `ID 0.1328`, **`OOD LSB dwarfs 0.2253` beating Published MOND/RAR `0.2304`!**).
  - `g3_galaxies_sparc_rar` (blind, with marginality rule + `feature_units`): **`ID RMSE 0.1817`, `OOD 0.2714`** (beats MLP `0.1897` ID, clean physical formula).
  - `g2_planets_trajectories` (blind): `ID RMSE 0.0032 -> 0.0026`, **`OOD RMSE 0.0247 -> 0.0173`** (beats Newton `0.0201` & MLP `0.0724` by 4.2×!).
  - **Marginality safeguard (`BUG-003b`):** `hinge_pos(j, knot)` is now only proposed once `linear(j)` is already active, eliminating flat-wall left-tail OOD collapse.
- **Location:** `san/advisers/protocol.py:55-69` (`VALID_FEATURE_KINDS`), `san/session/engine.py:64-155` (`_default_struct_bits`, `make_feature_spec`, `eval_feature_spec`).
- **Observed Symptom & Quantitative Impact:**
  - **Unified 14-Decade Gravity (`g4_unified_planets_to_galaxies`, Planets + SPARC 153 Galaxies):** `SANSession` only had discontinuous step `threshold` (`I(x > t)`) and quadratic `pos_part_prod`. Supplying generic 1D continuous hinges `max(0, x - t)` allowed SAN to autonomously discover the exact Newtonian-to-galactic transition knee ($a_0 \approx 10^{-10}\,\text{m/s}^2$, slope `0.991` above $\to$ `0.555` below, Solar System RMSE `0.040 dex`).
  - **6-Qubit Ising OOD (`qm_a_ising_gs`):** Without `abs(x)` (`|h_x|`), quadratic `-h_x^2` diverged on strong fields (`OOD RMSE 0.733` vs. MLP `0.074`), whereas true $E_0 \sim -|h_x|$ is piecewise-linear asymptotically.
- **Root Cause:** `VALID_FEATURE_KINDS` included `square`, `threshold`, and `pos_part_prod(i, j)` (bilinear hinge), but omitted univariate `abs` (`|x_j|`) and continuous 1D hinge (`hinge_pos`: `max(0, x_j - t)`).
- **Required Regression Test:** Unit test verifying exact recovery of a 1D broken power-law / piecewise-linear knee $y = x - 0.5\max(0, -x)$ and $y = -|x_0|$ with $R^2 > 0.95$ on ID **and** OOD, plus `0` false discoveries on permuted null.

---

## `BUG-004` — `KantorovichNovozhilovAbstractor.revise_on_new_batch()` raises `KeyError` on unseen `context_id`

- **Date:** 2026-12-30
- **Branch / Base Commit:** `san-red-plenty-bugfix` (base `f08de11`)
- **Severity:** `P2-Numeric/API`
- **Status:** `FIXED` (on `san-red-plenty-bugfix`, verified 90/90 pytest + `default_invariance` green)
- **Fix Summary & Post-Fix Impact:** Updated `KantorovichNovozhilovAbstractor.revise_on_new_batch()` (`san/hasa/reversible_abstractor.py:482-510`) to route any unseen `context_id` to the best-fitting existing cluster prototype (by average log-loss on the incoming batch), register the new context state cleanly, and apply the standard Novozhilov drift-split gate without crashing. Verified via `tests/test_reversible_abstractor_hasa.py::test_bug004_revise_on_new_batch_handles_unseen_ood_context` and `results/red_plenty_cross_domain/red_plenty_kn_post_fix_v2.json` (**4/4 unseen OOD contexts succeeded with 0 `KeyError`s**, e.g. SDSS OOD faint galaxies `0.848 -> 0.905` AUROC, `NullFD = 0`).
- **Location:** `san/hasa/reversible_abstractor.py:482-510` (`KantorovichNovozhilovAbstractor.revise_on_new_batch`)
- **Minimal Reproducer:**
  ```python
  import numpy as np
  from san.hasa import KantorovichNovozhilovAbstractor
  rng = np.random.default_rng(0)
  X = rng.normal(size=(200, 4))
  y = (X[:, 0] > 0).astype(float)
  kn = KantorovichNovozhilovAbstractor().fit({"ctx_a": (X[:100], y[:100])})
  kn.revise_on_new_batch("new_ood_ctx", X[100:], y[100:])  # Previously raised KeyError: 'new_ood_ctx'
  ```
- **Root Cause:** `revise_on_new_batch` indexed `self.contexts_[context_id]` directly without supporting registration of a newly encountered OOD context.
- **Required Regression Test:** `tests/test_reversible_abstractor_hasa.py::test_bug004_revise_on_new_batch_handles_unseen_ood_context` verifying unseen OOD context registration, zero crashes, and clean Novozhilov split on shifted batches.

---

## `BUG-005` — Super-exponential `square`/`pair_prod` inside `target_chart='log'` caused OOD explosion on real NASA Exoplanets

- **Date:** 2026-12-31
- **Branch / Base Commit:** `san-primitives-lens-compose` (off `d015a69`)
- **Severity:** `P1-Silent-OOD-Explosion`
- **Status:** `FIXED` (on `san-primitives-lens-compose`, verified `94/94` pytest + `0/18` null FDs)
- **Location:** `san/session/engine.py` (`_generate_autonomous_candidates`, `_screen_interactions_equivariant`, `_screen_active_compositions` when `self.target_chart == "log"`)
- **Observed Symptom & Quantitative Impact:** On `astro_b_exoplanet_eqt` (real NASA 6,041 exoplanets, host-star-disjoint), the new automatic Log Lens (`y_hat = exp(z_hat)`) cut ID RMSE `0.2158 -> 0.0785` (`R² = 0.967`), but selected `square(st_teff)` inside `exp(...)`. On ultra-hot OOD stars (`st_teff > 6000 K`), `exp(w * st_teff^2)` exploded to `OOD RMSE = 2150.39`.
- **Root Cause & Fix:** Any unbounded polynomial (`square`, `pair_prod`, `sq_diff`, `sum_sq`) inside `exp(...)` grows super-exponentially on OOD extrapolation, whereas `log_pos(x)` inside `exp(...)` yields exact power-law scaling `x^a`. Prohibited super-exponential polynomial & periodic terms inside `target_chart='log'`, promoted `log_pos` to canonical 4-bit power-law status inside log-chart, and restricted `log_pos`/`inv_pos`/`sin`/`cos`/`ratio_pos` to continuous columns (`n_unique > 12` on `X_train`).
- **Post-Fix Impact:** `astro_b_exoplanet_eqt` OOD RMSE dropped `2150.39 -> 0.2194` (beating both Prev SAN `0.2763` and MLP `0.2689`) while keeping ID RMSE `0.0783` (`R² = 0.967`, exact Kepler exponent `log_pos(P) = -0.333`).
- **Required Regression Test:** `tests/test_san_session_and_advisers.py::test_automatic_log_lens_recovers_power_law_and_persists_with_zero_null_fp` (`OOD R² > 0.98`, `NullFD = 0`).

---

## `BUG-006` — `compose_ratio_pos` dividing by sign-indefinite `pair_prod` caused OOD pole on Chess KRK

- **Date:** 2026-12-31
- **Branch / Base Commit:** `san-primitives-lens-compose` (off `79f257c`)
- **Severity:** `P1-Silent-OOD-Explosion`
- **Status:** `FIXED` (on `san-primitives-lens-compose`, verified `94/94` pytest + `0/18` null FDs)
- **Location:** `san/session/engine.py` (`_screen_active_compositions` denominator eligibility & floor)
- **Observed Symptom:** On `chess_a_krk_depth` seed `137`, `pair_prod_0_1` happened to stay positive on the training White-King files `a..d`, so `compose_ratio_pos(neg_part_prod_5_1, pair_prod_0_1)` passed train/val screening (`ID RMSE = 1.3832`) and then hit a pole (`OOD RMSE = 175.26`) when unseen OOD White-King files crossed `0`.
- **Root Cause & Fix:** Added `_is_safe_pos_denom` restricting `ratio_pos`/`inv_pos`/`inv_sum_sq` denominators to structurally non-negative or positive continuous features strictly bounded away from zero (`min > 0.1 * std`), with a pole-safe `0.5 * min_train` floor.

## PG-01 · Unary graph reuse must preserve port identity

- **Date** 2027-01-01
- **Branch and commit** `math-graph-rank-splits`, draft after `0847a9e0`.
- **Severity** High if admitted. The independent coefficient check blocked the candidate.
- **Status** Corrected in the first committed library implementation.
- **Location** `san/hasa/polynomial_library.py:38`, `_Builder.copy`.
- **Minimal reproducer** Compile the sparse case at seed 70101 with `language="learn"`. A smaller substitution test is the sum of x², xy and y².
- **Observed symptom and impact** The draft matched xy as a square. The degree-five coefficients 3 and 3 became 6 and 0. Compilation raised `ArithmeticError("decoded program failed the coefficient certificate")`. No invalid output was accepted.
- **Root cause** Candidate collection required one distinct variable. Substitution checked only anonymous operator trees, which lose the distinction between two copies of x and two different variables.
- **Temporary workaround** Use `language="core"` to disable definitions. Keep the exact decoded-program check enabled.
- **Required regression test** `WeightedGraphTests.test_unary_must_not_match_distinct_ports` checks the failing input and all mined options for the smaller example. Every substitution now also checks the number of distinct ports.

## PG-02 · Recompiling a lowered graph can oscillate

- **Date** 2027-01-01
- **Branch and commit** `math-graph-rank-splits`, reproduced from `5e007a1e`.
- **Severity** High for description-length comparisons and hard budgets. No polynomial identity error detected.
- **Location** `san/hasa/polynomial_library.py` in `_Builder.copy`, and the input route in `san/hasa/polynomial_graph.py`.
- **Minimal reproducer** Compile `{(1,0):3,(1,1):15}` in `learn` or `core`. Feed each resulting graph to the compiler at unit prices with no other changes.
- **Observed symptom and impact** 69, 65, 69, 65 bits. Some sparse graphs alternate between different instructions at equal bit counts. Charging a budget against this sequence depends on phase.
- **Root cause** A new depth-first traversal visits the larger operand ID first. Commutative node inputs are subsequently sorted by ID. Repeating the traversal can reverse the order again. Operand widths depend on the emitting node index.
- **Status** Fixed on the research branch after user approval. Pre-fix codewords archived in `benchmarks/polynomial_graph/hierarchy/legacy_before.json`.
- **Temporary workaround** Keep one fixed catalogue during conversion.
- **Required regression test** Recompile the decoded output at fixed and shifted prices. Check identical codewords as well as coefficients at each return to the same price.

The patch preserves input order when a DAG is already lowered and favours regenerated routes on ties. A further witness at seed 73559 went from 175 to 171 bits once after decoding a paid body, then stabilised. The deterministic learned-body writer now tries up to four strict improvements before returning. Tests cover both cases. The observed same-price codeword discrepancies fell from 11/40 to 0/40 sequences. All 60 follow-up expressions were stable across five passes. This is a bounded check, not a proof for every graph.

## RH-01 · Session screen metrics are invisible to the reasoning adviser’s F45 check

- **Date and revision** 1 January 2027, `san-attribution-audit` at `4fee2568848df02bee7bc1da2f95af6230e2af75`.
- **Severity and status** Medium, open. The test harness only observes the existing behaviour. No engine changes.
- **Location** `san/session/engine.py` lines 1353–1405 and 2162–2163. `san/advisers/reasoning_helper.py` lines 381–393 and 418–425.
- **Minimal reproducer** Run `helper_trials.block(('linear',712300))` with the module in `benchmarks/attribution` on PYTHONPATH and inspect the helper row’s second event. The screen reports R² 0.8862 and error rate 0.1282 at threshold 1.5. No F45 flag.
- **Observed symptom and impact** Zero F45 triggers in 80 eligible consultations from 20 independent sessions. The high-fit and high-error condition is missed. The R² input to maturity assessment also follows this lookup. No causal prediction penalty has been measured.
- **Root cause** The session supplies `val_metrics.r2` and `val_metrics.cat_rate`. The adviser reads `val_r2` or `metrics.val_r2` and `catastrophic_rate`. Direct tests pass hand-constructed adviser fields.
- **Temporary workaround** None in this experiment. Review the screen table separately. Keep confirmation and test labels private.
- **Required regression test** Exercise an actual session through inspection and advice on both sides of the two thresholds. Verify F45 and the saturation decision, preserving direct-field callers and excluding confirmation metrics. Check a high-fit low-error negative control.

**2 January 2027 · RH-01 resolved.** The adviser accepts the existing screen-only fields as fallbacks for fit and catastrophic rate. Direct inputs retain precedence, including explicit zeros. Replaying the 565 archived screens now flags all 80 eligible cases. The live 600-session rerun with the original budget produced 60 eligible calls and flagged all 60. Predictions were unchanged. The reduced count led to RH-02 below.

## RH-02 · Duplicate adviser call and time charges

- **Date and revision** 2 January 2027, `san-attribution-audit` at `b67f3106`, also observed after RH-01.
- **Severity and status** Medium, open at discovery. This affects the number of consultations permitted by a local budget.
- **Location** `san/advisers/reasoning_helper.py` end of advise, `san/session/engine.py` in step and `san/advisers/builtin.py` in CompositeAdviser.
- **Reproducer** Run the linear task, seed 712300, helper arm of helper_trials under RH-01. Three nonempty replies consume a six-call allowance.
- **Observed effect** The new F45 reply consumes two calls. The final consultation can be skipped before the six-call allowance is actually spent. The local helper uses no external service.
- **Cause** The helper records spend directly on the passed budget. The session and composite also record returned advice, including its elapsed time.
- **Scope and workaround** Use measured process CPU for the fixed-compute comparison and allow ample free local calls so this ceiling cannot bind.
- **Regression criteria** One charge per nonempty reply, including time. Standalone charging, zero spend for no advice, composite capacity and session ceilings must hold.

## RH-T1 · Timing in new isolation test

- **Date and status** 2 January 2027, low severity, draft regression test for RH-01.
- **Location and reproducer** In test_rh01_screen_contract_and_confirmation_isolation compare all screen fields after changing only confirmation labels at fixed model state.
- **Observed effect and cause** Two evaluations took 60 and 54 microseconds. Only eval_wall_seconds differed. Exact dictionary equality spuriously failed.
- **Regression criteria** Keep all scientific metrics, audit decisions and actions in the comparison. Exclude only elapsed time. No engine change is required.

## RH-03 · Aggregate saturation prevents recovery of masked interactions

- **Date and revision** 2 January 2027, `san-attribution-audit` at `5e3fd7b3`.
- **Severity and status** High in the synthetic masked regime. Open policy limitation, measured without changing defaults.
- **Location** `san/advisers/reasoning_helper.py` in assess_maturity_policy and the F34/F41 widening condition. `san/session/engine.py` in _generate_autonomous_candidates.
- **Reproducer** Run the masked condition in `benchmarks/attribution/helper_compute.py`, seed 949300, with native, helper, no_f45 and open. Compare the completed models.
- **Observed effect** Both interactions lost in 32/32 masked fits with the helper. Mean rare-event large-error frequency reached 46.53% despite mean test R² of 0.9935.
- **Mechanism** A single strong term can exceed the 0.96 screening R² ceiling with reducible error left over. Saturation inhibits advice to explore pairs. The engine’s automatic pairwise fallback only runs with no adviser. A diagnostic request from F45 does not by itself add hypotheses.
- **Experimental control** Setting the optional helper ceiling to 1.0 restored the interactions here. A noise-free dataset may still reach this ceiling. This change has not been adopted as a new default.
- **Regression criterion for a future revision** Compare mask strengths at fixed CPU with confirmed recovery, rare-event losses, true noise floors and correlated decoys. Preserve standalone API behaviour and do not use confirmation labels for ranking.

**2 January 2027 · RH-02, RH-03 and RH-T1 repair on san-attribution-audit, based on e86ffab3.** The session and composite pass copies of the available budget, then charge their own ledgers once for the returned advice. The standalone helper charges only for a safe reply. At a stall, an existing training residual pair or triple now overrides the aggregate R² fallback. Explicit headroom, the independent confirmation gate and the 0.96 fallback for empty screens remain in place. This change allows another search and does not certify a mechanism or a noise floor. In the first draft the override also changed the label during progress on seed 712300, where a chance training pair scored 0.174. The final policy only changes a stalled decision. The isolation regression compares every scientific metric, audit and action while excluding only eval_wall_seconds. See tests/test_rh_repair.py for checks with high fit and low tail incidence, a real masked fit, perturbed confirmation labels, standalone, session and composite accounting.

**Verification at [49def912](https://github.com/jutaipal/self-abstracting-networks/commit/49def91288b5ddccd752a9b35c031584aff09d79).** The original masked regression now recovers both pairs in 32/32 trials. The fresh comparison recovers both in 31/32, matching native SAN. The high-fit noise control never requested widening with the repaired helper. See [repair report](benchmarks/attribution/RH_REPAIR.md). The repair is scoped to the adviser. It does not remedy upstream filtering losses or guarantee exhaustive discovery.

## RH-T2 · Optional rejection trace

- **Date, location and status** 2 January 2027, `san-attribution-audit` after 49def912, low severity, separate draft analysis of seed 952125.
- **Reproducer and cause** The draft tried to iterate `s.revision_history` directly. The RevisionHistory container stores a records list and does not implement iteration.
- **Impact and scope** The extra trace stopped with TypeError after checking the native prediction digest. No timed run, summary or helper code calls this draft.
- **Evidence available independently** The saved test predictions, active input sets and error counts agree for all three terminal models on this seed.
- **Regression criterion** Trace the stored revisions and match the three archived terminal prediction digests before interpreting the rejection history.
