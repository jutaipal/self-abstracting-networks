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

---

## `BUG-007` — Constant columns (`std == 0`) form `pair_prod(const, x)` and game L2 ridge penalty to beat `linear(x)`

- **Date:** 2026-12-31
- **Branch / Base Commit:** `san-primitives-lens-compose` (`019edf7`)
- **Severity:** `P1-Silent-Misattribution`
- **Status:** `FIXED` (on `san-primitives-lens-compose`, verified `99/99` pytest green)
- **Fix Summary:** Filtered zero-variance columns out of pairwise screening, skipped redundant `abs(x)` on strictly non-negative columns, and made `_fit_ridge` uniformly scale-invariant across all columns. Verified `X = [4.0, x], y = x` now selects cleanly `[('linear_1', 1.0)]` (`test_bug007_constant_column_never_games_ridge_and_bug008_log_lens_recovers_exponential`).
- **Location:** `san/session/engine.py` (`_screen_interactions_equivariant` missing zero-variance filter + `_fit_ridge` unstandardized L2 penalty when feature stds are within `[0.05, 15]`)
- **Minimal Reproducer:**
  ```python
  import numpy as np
  from san.session import SANSession, SessionBudget
  rng = np.random.default_rng(0)
  x = rng.uniform(0, 6, 800)
  X = np.column_stack([np.full(800, 4.0), x])
  sess = SANSession(X[:400], x[:400], X[400:], x[400:], strategy={"interaction_order": 2}, budget=SessionBudget(max_rounds=4), seed=42)
  sess.run()
  print([(sp.feature_id, round(w, 4)) for sp, w in zip(sess.active_features, sess.weights_)])
  # Output: [('pair_prod_0_1', 0.25)] instead of [('linear_1', 1.0)]!
  ```
- **Observed Symptom:** On `graph_go_4stone_snakes`, SAN selected `pair_prod(walk_seed_deg, walk_boundary_state_0)` (`w = +0.25`, `8` bits) instead of `linear(walk_boundary_state_0)` (`w = +1.0`, `4` bits) because `walk_seed_deg = 4.0` was constant and multiplying `x` by `4` cut unstandardized L2 ridge shrinkage 16× on near-zero-noise data.
- **Suggested Fix:** Exclude zero-variance (`std <= 1e-8`) columns from pairwise interaction screening AND apply scale-invariant ridge uniformly across all feature columns so multiplying a column by a constant `c` never changes ridge shrinkage.

---

## `BUG-008` — Automatic Log Lens (`_try_automatic_log_lens`) vetoes true exponential/power-law laws via unweighted raw-$y$ RMSE & penalizes `linear` inside `log` chart

- **Date:** 2026-12-31
- **Branch / Base Commit:** `san-primitives-lens-compose` (`019edf7`)
- **Severity:** `P2-Numeric/API`
- **Status:** `FIXED` (on `san-primitives-lens-compose`, verified `99/99` pytest green)
- **Fix Summary:** Put `linear` (`exp(a*x)`) and `log_pos` (`x^a`) on equal 4-bit footing inside `target_chart='log'`, removed premature raw-MSE shortcut when log-RMSE > `0.04`, and gated `_try_automatic_log_lens` on Jacobian-exact NLL bits plus multi-scale log-RMSE improvement (`OOD R² > 0.99` on exponential Gutenberg–Richter decay; also confirmed real live USGS `M 2.5..4.5` catalog has genuine sub-`M 4.0` seismic completeness rolloff).
- **Location:** `san/session/engine.py` (`_try_automatic_log_lens` line `delta_cf_rmse < 0.0` + `_generate_autonomous_candidates` `lin_sb = 6.0` inside `target_chart == "log"`)
- **Observed Symptom:** On real USGS global earthquakes (`earth_usgs_gutenberg_richter`, true exponential Gutenberg–Richter $\log N = a - b M$) and real World Bank GDP (`econ_wb_cobb_douglas`), unweighted raw-$y$ RMSE is dominated by the top 1% largest values (`N ~ 1,500` or US/China GDP), vetoing the Log Lens even when exact Jacobian-corrected raw-$y$ NLL improves; meanwhile charging `linear` 6 bits vs. `log_pos` 4 bits inside `target_chart='log'` biased USGS toward `log(M)` instead of exact `linear(M)` (`exp(-b M)`).
- **Suggested Fix:** Inside `target_chart='log'`, charge `linear` and `log_pos` equally (`4.0` bits each, representing exact exponential vs. power-law scaling), and gate `_try_automatic_log_lens` strictly on Jacobian-exact raw-$y$ NLL bits + log-space RMSE (or relative error) rather than unweighted raw-$y$ RMSE.

---

## `BUG-009` — `enable_prune_replace=True` recomputes `eval_feature_spec` in an uncached inner loop (10× slowdown on large $N$)

- **Date:** 2026-12-31
- **Branch / Base Commit:** `san-primitives-lens-compose` (`019edf7`)
- **Severity:** `P2-Performance`
- **Status:** `FIXED` (on `san-primitives-lens-compose`, verified `99/99` pytest green)
- **Fix Summary:** Added train/val evaluated-column memoization (`_col_cache_tr`, `_col_cache_va`) inside `SANSession._build_design` (cleared on state restore), eliminating redundant `eval_feature_spec` passes inside prune/swap loops.
- **Location:** `san/session/engine.py` (`_try_backward_prune`, `_try_one_for_one_swap`, `_build_design`)
- **Observed Symptom:** On `traffic_uci_bike_hourly` (`N = 17,379`, `10` active features), Wave-3 took `196s` (mostly in `_try_backward_prune` + `_try_one_for_one_swap` calling `_build_design` without caching evaluated train/val feature columns).
- **Suggested Fix:** Memoize evaluated `(X_train, X_val)` columns by `feature_id` inside `SANSession` so repeated ridge/prune/swap evaluations simply stack cached 1D arrays in microseconds.

---

## `BUG-010` — Small-$N$ binary `val_confirm` power cliff rejects strong clinical rules (`n_confirm < 35`)

- **Date:** 2026-12-31
- **Branch / Base Commit:** `san-primitives-lens-compose` (`c835388`)
- **Severity:** `P2-Statistical-Power`
- **Status:** `FIXED` (verified `109/109` pytest + `default_invariance` green, `0/40` compact binary null FPs!)
- **Fix Summary & Post-Fix Impact:** For compact binary `{0, 1}` datasets (`n_val < 120`, no adviser, default `val_confirm_frac`), `SANSession` now activates `_train_ranked_full_val_confirm`: candidate ranking uses strictly `X_train` penalized BIC (`0` access to `X_val`), allowing **100% of `X_val`** (`2.86×` more confirmation evidence) to serve as strictly untouched `val_confirm` for the single `K_out = 1` top candidate under exact Law-2 anytime Kraft MDL (`test_bug010_small_n_binary_recovers_signal_with_zero_null_fp`, `0/10` + `0/40` null FPs!).
  - **`BreastMNIST` (Breast Ultrasound):** `0` rules (`AUROC 0.500`) $\to$ **`1` rule (`AUROC 0.7786`, beating the 2D CNN `0.6312` by `+14.7` pts!)**: `|img_grad_std - img_aniso|`, `NullFD = 0`.
  - **`UCI Heart Disease (Cleveland)`:** `0` rules (`0.500 / 0.500`) $\to$ **`1` rule (`ID 0.778 / OOD age>60 0.814`, matching MLP OOD `0.817`!)**: `pair_prod(cp, thal)`, `NullFD = 0`.
- **Location:** `san/session/engine.py:409-448, 2188-2218` (`_train_ranked_full_val_confirm` + train-BIC ranking)
- **Observed Symptom & Quantitative Impact:**
  - On `UCI Heart Disease (Cleveland)` (`n_train=130, n_val=54 -> n_val_confirm=19`) and `BreastMNIST` (`n_val=78 -> n_val_confirm=27`), `SANSession` returned **`0` rules** (`AUROC 0.500`), whereas simple logistic regression (`H0`) achieved **`0.899`** and **`0.833`** AUROC.
  - Direct trace on UCI Heart Round 1 showed SAN **did** find the right top feature (`delta_screen = -2.34 bits`, `delta_nll_confirm = -5.28 bits`), falling just **`1.04 bits`** short of the anytime Kraft barrier `req = 6.32 bits` (`kraft_warp_margin_bits(k_out=1, warp_idx=1, alpha=0.05)`). Moreover, charging full `+8.0` model_bits on a tiny binary `val_screen` required `> 9.0` bits on 22 coin flips before confirmation even ran.
- **Root Cause:** Fixed `val_confirm_frac = 0.35` starved `val_confirm` on compact binary datasets (`n_val < 120`, where Bernoulli entropy is strictly $\le 1$ bit/row) AND double-penalized tiny `val_screen` splits with full `model_bits`.
- **Required Regression Test:** `tests/test_wave5_primitives.py::test_bug010_small_n_binary_recovers_signal_with_zero_null_fp` (`AUROC > 0.80` on signal, `0/10` false discoveries on permuted compact binary nulls).

---

## `BUG-011` — `TabularNeuralPioneerAdviser` confounder audit misses collinear / partially-noisy confounders (`confounder_warning = False` on hijacked MLP)

- **Date:** 2026-12-31
- **Branch / Base Commit:** `san-primitives-lens-compose` (`c835388`)
- **Severity:** `P1-Silent-Safety-Miss`
- **Status:** `FIXED` (verified `109/109` pytest green)
- **Fix Summary & Post-Fix Impact:** Augmented `TabularNeuralPioneerAdviser` (`san/hasa/tabular_pioneer.py:183-214`) to measure the protected channel(s)' standalone linear out-of-sample $R^2$ on `val_screen` (`confounder_standalone_r2`) alongside joint MLP gradient share (`confounder_attr_share`), triggering `confounder_warning = (conf_share > 0.25) or (conf_standalone_r2 > 0.25)`.
  - **`clin_u_shape_confounder`:** `confounder_warning` flipped `False -> True`, while Guarded U-SAN holds **`ID R² = +0.987 / OOD R² = +0.982`** vs. Unguarded MLP hijacked to **`OOD R² = -0.693`** (`test_bug011_tabular_pioneer_flags_collinear_confounder`, `False` on uninformative noise).
- **Location:** `san/hasa/tabular_pioneer.py:183-214` (`TabularNeuralPioneerAdviser._fit_critic_and_extract` confounder audit)
- **Observed Symptom & Quantitative Impact:**
  - On `clin_u_shape_confounder` (U-shaped physiological homeostasis $y = f(\text{BP}, K^+) + \varepsilon$, plus collinear hospital-treatment confounder `drug = y + N(0, 0.4)` that flips sign OOD), an unguarded MLP was severely hijacked (`ID R² = +0.964 -> OOD R² = -0.693`), yet `TabularNeuralPioneerAdviser` reported **`confounder_attr_share = 0.0371, confounder_warning = False`**.
- **Root Cause:** The audit only checked the protected channel's share of the *joint* MLP input gradient (`conf_share > 0.25`). When the true nonlinear physiological signals (`BP`, `K+`) had lower noise (`0.10`) than the collinear confounder (`0.40`), a joint MLP assigned steeper local derivatives to `BP`/`K+`, hiding a confounder that alone predicted `y` with `R² ~ 0.85`.
- **Required Regression Test:** `tests/test_wave5_primitives.py::test_bug011_tabular_pioneer_flags_collinear_confounder`.

---

## `BUG-012` — `ImplicitInvariantDiscoverer` excludes target column $x_j$ from RHS, preventing recovery of non-separable implicit laws like Lambert $W$ (`ln(1 - R_inf) = -R0 * R_inf`)

- **Date:** 2026-12-31
- **Branch / Base Commit:** `san-primitives-lens-compose` (`c835388`)
- **Severity:** `P2-Algorithmic-Gap`
- **Status:** `FIXED` (verified `109/109` pytest green, `0` false invariants on noise & positive noise!)
- **Fix Summary & Post-Fix Impact:** Added Pass 2 in `ImplicitInvariantDiscoverer.discover` (`san/hasa/implicit_law.py:96-210`) for strictly nonlinear left-hand charts (`ln(1 - x_j)`, `x_j^2`), offering explicit non-separable multiplicative cross-terms `{x_j * x_k : k != j}` (never raw `x_j`!) guarded by a **val-confirm partner-variable permutation check** (shuffling $x_k$ must destroy $R^2$, mathematically blocking tautologies).
  - **`Blind_SIR_LambertW` (zero target column `y`):** Recovered the **exact 1-rule implicit law `ln(1-R_inf) = -1.0000*linear_R_inf*R0 - 0.0000` (`test R² = 1.00000`)** instead of the earlier 3-rule cosine/reciprocal approximation; `Blind_Pure_Noise_Null` & positive-noise null remain **`0` false invariants**!
- **Location:** `san/hasa/implicit_law.py:96-210` (`ImplicitInvariantDiscoverer.discover`)
- **Observed Symptom & Quantitative Impact:**
  - On `Blind_SIR_LambertW` (unlabeled table `[R0, R_inf, distractor]` obeying exact `ln(1 - R_inf) = -R0 * R_inf`), `ImplicitInvariantDiscoverer` previously returned a 3-rule explicit cosine/reciprocal approximation (`n_rules=3`) instead of the exact 1-term implicit conservation law.
- **Root Cause:** Line `77` excluded `j` from `other_idx = [k for k in range(d) if k != j]`, making it impossible to form a non-separable cross-term $x_j \cdot x_k$ (`R0 * R_inf`) on the RHS when predicting a nonlinear chart $g(x_j) = \ln(1 - x_j)$ on the LHS.
- **Required Regression Test:** `tests/test_wave5_primitives.py::test_bug012_implicit_discoverer_recovers_exact_1_rule_lambert_w_and_blocks_tautologies`.

---

## `BUG-013` — Correlated spectral/genomic bands monopolize `max_candidates` in wide `d ≫ n` tables

- **Date:** 2026-12-31
- **Branch / Base Commit:** `san-primitives-lens-compose` (`559f680`)
- **Severity:** `P1-Silent-Blindspot`
- **Status:** `FIXED` (verified `114/114` pytest green, `0` null FPs at `d = 600` and `d = 2,000`!)
- **Fix Summary & Post-Fix Impact:** Added vectorized correlation ranking + greedy correlation non-maximum suppression (`|corr| < 0.70` across both active-round picks AND previously rejected linear bands, including disguised univariate nonlinear clones like `sin(x_137)`) in `san/session/engine.py` (`_generate_autonomous_candidates` when `d > 24`).
  - **`d = 2,000` correlated AR(1) spectra (`n_train = 150, n_val = 100`, 5 seeds):** **5/5 seeds recovered both peaks (`137`, `842`) + their exact product (`mean R² = 0.9827`, up to `0.9999` vs. Ridge `0.201`)** with `NullFD = 0`!
  - **Regression Test:** `tests/test_wave6_stress_fixes.py::test_bug013_wide_correlated_spectra_nms_surfaces_both_peaks_and_zero_null_fp`.
- **Location:** `san/session/engine.py` (`_generate_autonomous_candidates`)

---

## `BUG-014` — Imbalanced / rare-event binary datasets starve `val_confirm` even when `n_val >= 120`

- **Date:** 2026-12-31
- **Branch / Base Commit:** `san-primitives-lens-compose` (`559f680`)
- **Severity:** `P2-Statistical-Power`
- **Status:** `FIXED` (verified `114/114` pytest green, `0/15` rare-event null FPs!)
- **Fix Summary & Post-Fix Impact:** Extended `_train_ranked_full_val_confirm` in `san/session/engine.py` to trigger whenever `n_va < 120 or min(n_pos_va, n_neg_va) < 50` (0 `X_val` peeking during train-BIC ranking + exact Law-2 Kraft on 100% untouched `X_val`), and added stratified binary confirm splitting when an adviser or custom `val_confirm_frac` is used so minority classes are never zeroed out.
  - **Extreme `1.2%` rare-event anomalies (10 seeds):** `2/10` seeds (`AUROC 0.584`) $\to$ **`9/10` seeds (`AUROC 0.8579`, `0` crashes, `0/10` null FPs!)**.
  - **Real FDA `ClinTox` (`7.6%` toxic drugs):** `0` rules (`0.500`) $\to$ **`1` rule (`BalabanJ`, `AUROC 0.6762`, `NullFD = 0`)**.
  - **Regression Test:** `tests/test_wave6_stress_fixes.py::test_bug014_imbalanced_rare_event_binary_recovers_signal_with_zero_null_fp`.
- **Location:** `san/session/engine.py:420-476`

---

## `BUG-015` — Gaussian NLL & L2 ridge are blinded by 1% heavy-tailed (`50σ`) sensor outliers

- **Date:** 2026-12-31
- **Branch / Base Commit:** `san-primitives-lens-compose` (`559f680`)
- **Severity:** `P2-Numeric/Robustness`
- **Status:** `FIXED` (verified `114/114` pytest green, `0` false discoveries on Student-$t$ noise!)
- **Fix Summary & Post-Fix Impact:** Added opt-in heavy-tailed Student-$t$ likelihood mode (`strategy={"robust_loss": "student_t"}`) featuring Winsorized residual screening, 10-step Student-$t$ IRLS readout, exact normalized `_student_t_profile_nll_bits` (keeping anytime Law-2 Kraft validity exact!), and MAD-based `_robust_scale_err`.
  - **`outlier_50sigma_1pct` (1% `+50σ` cosmic-ray spikes in train & val):** Gaussian SAN `R² = 0.6663` (missed `x1`) $\to$ **Student-$t$ SAN `R² = 1.0000` (`weights = [2.009, -1.503]`, `RMSE = 0.0108`)**!
  - **Regression Test:** `tests/test_wave6_stress_fixes.py::test_bug015_student_t_robust_loss_resists_50sigma_outliers_and_zero_null_fp`.
- **Location:** `san/session/engine.py` (`_student_t_profile_nll_bits`, `_fit_ridge`, `_evaluate_mdl_splits`)

---

## `BUG-016` — Native multiclass targets (`K >= 3`) are silently treated as continuous regression, causing large label-ordering artifacts

- **Date:** 2026-12-31
- **Branch / Base Commit:** `san-primitives-lens-compose` (`559f680`)
- **Severity:** `P1-Silent-Misattribution`
- **Status:** `FIXED` (verified `114/114` pytest green, `0.000000` label-permutation gap!)
- **Fix Summary & Post-Fix Impact:** Added native label-permutation-invariant `MulticlassSAN` (`san/session/multiclass.py`, exported from `san.session`), wrapping independent Kraft-gated binary One-vs-Rest `SANSession` classifiers with identical per-class seeding for exact invariance to arbitrary integer or string class labels.
  - **Real `DermaMNIST` 7-class skin microscopy:** Naive integer SAN `41.8%` vs `21.8%` (`20.0`-pt ordering artifact!) $\to$ **`MulticlassSAN 68.0%` under BOTH orderings (`gap = 0.000000`)**, close to Multinomial Logistic (`72.4%`), with `0` rules on pure multiclass noise!
  - **Regression Test:** `tests/test_wave6_stress_fixes.py::test_bug016_multiclass_san_is_label_permutation_invariant`.
- **Location:** `san/session/multiclass.py`, `san/session/__init__.py`

---

## `BUG-017` — Silent `NaN -> 0.0` coercion in `eval_feature_spec` corrupts nonzero-mean features (`R²: 1.000 -> 0.156`)

- **Date:** 2026-12-31
- **Branch / Base Commit:** `san-primitives-lens-compose` (`559f680`)
- **Severity:** `P1-Silent-Corruption`
- **Status:** `FIXED` (verified `114/114` pytest green!)
- **Fix Summary & Post-Fix Impact:** Added train-only per-column finite median tracking (`_train_col_medians`) and fast-path `_sanitize_X` in `SANSession.__init__` and `_predict_with_params` (zero overhead on clean finite arrays, zero val/test leakage), plus explicit finite validation on `y_train`/`y_val`.
  - **Nonzero-mean (`mean = 120, std = 10`) with `5%` `NaN` sensor dropouts:** `R² = 0.1559` (slope `0.289`, missed `x1`) $\to$ **`clean R² = 0.9998`, `NaN test R² = 0.9537` (`weights = [2.016, -1.494]`)**!
  - **Regression Test:** `tests/test_wave6_stress_fixes.py::test_bug017_nonzero_mean_nan_imputes_to_train_median`.
- **Location:** `san/session/engine.py` (`SANSession.__init__`, `_sanitize_X`, `_predict_with_params`)

---

## `BUG-018` — Binary `val_screen` double-penalizes `delta_model_bits` on imbalanced splits just above `n_min_va >= 50`

- **Date:** 2026-12-31
- **Branch / Base Commit:** `hasa-v1-rc1` (`11085e03`) / `san-primitives-lens-compose` (`fc54e19c`)
- **Severity:** `P2-Regression / Statistical-Power`
- **Status:** `FIXED` (verified `162/162` pytest green on `hasa-v1-rc1`, `120/120` on `san-primitives-lens-compose`, `0/10` imbalanced binary null FPs!)
- **Symptom & Root Cause:** Caught during the full 7-suite cross-domain science regression sweep on `hasa-v1-rc1`. On `graph_bbbp_pure_topo` (`n_va = 319`, `59` negatives — just above `BUG-014`'s `min(n_pos, n_neg) < 50` trigger), stratified binary splitting allocated `38` negatives to `val_screen` and `21` to `val_confirm`. Because `SANSession.step()` gated `val_screen` using `delta_sc = delta_nll_screen + delta_model_bits < -1.0` (`+8b` linear / `+12b` pair), a true rule (`pair_prod_g_n_leaves_g_hetero_edges`) that gained `-6.49b` NLL on `val_screen` AND crushed the untouched Law-2 Kraft barrier on `val_confirm` (`-11.21b < -8.91b`) was rejected (`delta_sc = +5.51b > -1.0`), dropping `graph_bbbp_pure_topo` from `k=1` (`0.8137` OOD) to `k=0` (`0.5000`).
- **Fix Summary & Post-Fix Impact:** Kept `val_screen_mdl_bits` for Occam candidate ranking, but for split binary `val_screen`/`val_confirm` gated the screen pre-check on pure out-of-sample screen NLL (`delta_sc_gate = delta_sc - delta_model_bits < -1.0`) while leaving the untouched `val_confirm` Law-2 anytime Kraft barrier (`delta_nll_cf < -confirm_req_bits` and `delta_rmse < 0.0`) completely unchanged (regression targets remain bit-for-bit unchanged).
  - **`graph_bbbp_pure_topo`:** `k=0 (0.5000 / 0.5000)` $\to$ **`k=1 (0.6906 ID / 0.8137 OOD, beating MLP 0.8062 and H0 0.7874, NullFD = 0)`** (`pair_prod_g_n_leaves_g_hetero_edges`).
  - **`fin_sp500_return_dir` & 10 imbalanced binary nulls:** `k=0`, `0/10` false discoveries.
  - **Regression Test:** `tests/test_wave6_stress_fixes.py::test_bug018_imbalanced_binary_val_screen_does_not_double_penalize`.
- **Location:** `san/session/engine.py` (`SANSession.step`)

---

## `BUG-019` — Linear-deflation NLL veto locks out exact symbolic laws when Fluid already reaches high $R^2$ (e.g. Stage 0 of `progressive_primitive_ladder=True`)

- **Date:** 2026-12-31
- **Branch / Base Commit:** `fix/hasa-desktop-security-packaging` (`ca0e0378`)
- **Severity:** `P2-Abstraction-LockIn / OOD-Regression`
- **Status:** `FIXED` (verified `0/3` null FPs, `exact_lorentz_law` `ladder=True` OOD `0.870 -> 1.000`, `k: 1 -> 3`, `alpha: 1.00 -> 0.00`)
- **Symptom & Root Cause:** On `exact_lorentz_law` ($F_x = E_x + v_y B_z - v_z B_y + 0.02\epsilon$) under `progressive_primitive_ladder=True`, Round 1 (Stage 0, linear only) accepted `linear_0` and fitted Fluid to `j_r2 = 0.9991` (`RMSE ~ 0.03`). In Round 2 (Stage 1), Neural Pioneer proposed BOTH missing exact laws (`pair_prod_5_7`, `pair_prod_4_8`) as its #1 and #2 candidates, yet `_screen_and_confirm_crystal_candidates` rejected them in Rounds 2, 3, and 4 because the un-refitted linear-projection deflation proxy (`gf - beta * df`) had a tiny mismatch against a `0.03`-RMSE Fluid network, producing `gain_j_cf < -1.5` bits and triggering the hard veto before Step 5 could refit Fluid (even though `gain_c_cf > threshold_bits` cleared exact Law-2 Kraft on untouched `val_confirm` by >100 bits and Step 6 already runs a full post-refit reversibility rollback!).
- **Fix Summary & Post-Fix Impact:** In `_screen_and_confirm_crystal_candidates` (`_eval_trial` and `accept_cryst`), kept exact Law-2 Kraft `gain_c_cf > threshold_bits` intact while allowing economic crystallization when `gain_c_cf > max(2 * threshold_bits, 15.0)` and the un-refitted deflated RMSE stays within `+0.10 * std(y)` (letting Step 5 refit Fluid and Step 6 guard untouched `val_confirm` NLL via rollback).
  - **`exact_lorentz_law` (`ladder=True`):** `k=1, alpha=1.00, OOD R² = +0.8701` $\to$ **`k=3 (['linear_0', 'pair_prod_4_8', 'pair_prod_5_7']), alpha=0.00, retained=False, OOD R² = +1.0000`**.
  - **`phys_b_gravity` (`ladder=True`):** `C-part +0.27/+0.04` $\to$ **`+0.83/+0.51`**, Joint OOD `+0.942` $\to$ **`+0.973`**.
  - **`qm_b_bell_interference` (`ladder=True`):** `C-part +0.48/+0.52` $\to$ **`+0.79/+0.81`**, Joint OOD `+0.952` $\to$ **`+0.984`**.
  - **Null controls (`3/3` Gaussian seeds):** `0/3` Crystal FPs, `0/3` Fluid retentions (`alpha = 0.000`).
  - **Regression Test:** `tests/test_paired_neural_residue_gpu_ladder.py::test_bug019_staged_ladder_absorbs_exact_law_from_high_r2_fluid`.
- **Location:** `san/hasa/bidirectional_residual.py` (`BidirectionalResidualAbstractor._screen_and_confirm_crystal_candidates`)

---

## `BUG-020` — `CalibratedFluidMLP` applies smooth saturation to injected `phi_std` but leaves raw `x_std` unbounded, causing OOD residual spikes under 30–75$\sigma$ covariate shifts

- **Date:** 2026-12-31
- **Branch / Base Commit:** `fix/hasa-desktop-security-packaging` (`ca0e0378`)
- **Severity:** `P2-OOD-Stability`
- **Status:** `FIXED` (verified `8/8` real/science tasks improved on OOD under default `ladder=False`!)
- **Symptom & Root Cause:** On real high-redshift `astro_a_sdss_photoz` (`max|x_std| = 75.8σ` OOD, `15% > 6σ`) and `astro_b_exoplanet_eqt` (`33.0σ` OOD), `CalibratedFluidMLP.forward_with_hidden` smoothly bounded injected `phi_std` via `c * tanh(phi_std / c)` (`c = 8.0`) while passing raw `x_std` unclipped into `self.fc_x(x_std)`, causing Fluid's residual output on SDSS OOD to spike `4.3×` above its training maximum (`0.553` vs `0.129`) and drop OOD $R^2$ from Crystal's `+0.32` down to `+0.009`.
- **Fix Summary & Post-Fix Impact:** Applied the identical smooth $C^\infty$ saturation `x_b = c * torch.tanh(x_std / c)` (`c = injection_clip = 8.0`, preserving slope `1.0` near `0` and leaving `wide_uncalibrated` Law-3 ablation untouched) to `x_std` in `CalibratedFluidMLP.forward_with_hidden`.
  - **Default `ladder=False` (`8/8` OOD improvements, `0` regressions):**
    - `astro_a_sdss_photoz` OOD: `+0.009` $\to$ **`+0.140`** (`+0.131` gain; Crystal part `+0.32` $\to$ **`+0.45`**, beating MLP `+0.392`).
    - `chess_a_krk_depth` OOD: `+0.030` $\to$ **`+0.233`** (`+0.203` gain; beats standalone MLP `+0.222` on both ID `+0.903` and OOD `+0.233`).
    - `phys_b_gravity` OOD: `+0.975` $\to$ **`+0.987`**; `climate_noaa_keeling_co2` OOD: `+0.971` $\to$ **`+0.978`**; `traffic_uci_bike_hourly` OOD: `+0.625` $\to$ **`+0.632`**.
  - **Regression Test:** `tests/test_paired_neural_residue_gpu_ladder.py::test_bug020_calibrated_fluid_saturates_extreme_ood_x_spikes`.
- **Location:** `san/hasa/bidirectional_residual.py` (`_build_fluid_mlp`)

---

## `BUG-021` — `HASAOrchestrator` default `neural_residue_mode="auto"` silently launches Crystal+Fluid on `asa_worker=None` no-ASA ablation arms whenever GPU is idle

- **Date:** 2027-01-01
- **Branch / Base Commit:** `fix/hasa-desktop-security-packaging` (`50206ee4`)
- **Severity:** `P1-NonDeterministic-Ablation-Contamination`
- **Status:** `FIXED` (verified `181/181` pytest green on idle RTX 3060 GPU!)
- **Symptom & Root Cause:** When the local RTX 3060 GPU was busy (`>85%` util), `assess_gpu_headroom()` disabled `neural_residue_mode="auto"` and masked the defect; as soon as the GPU became idle, `tests/test_hasa_v040_abstraction_fixes.py::test_hasa_warm_crystal_beats_parallel_eki_only_no_asa` failed (`MAE 0.2000` vs `0.2222 - 0.05`) because `HASAOrchestrator._run_paired_neural_residue()` (`san/hasa/orchestrator.py:1471`) omitted `self.asa_worker is None` from its `eff_mode == "auto"` skip guard, causing the explicit `ParallelEKI_Only_NoASA` control arm (`asa_worker=None`) to run `BidirectionalResidualAbstractor` (Crystal + GPU Fluid MLP) anyway.
- **Fix Summary & Post-Fix Impact:** Added `self.asa_worker is None` to the `eff_mode == "auto"` skip guard in `HASAOrchestrator._run_paired_neural_residue()` (while leaving explicit `neural_residue_mode="always"` unaffected).
  - **`test_hasa_warm_crystal_beats_parallel_eki_only_no_asa` (idle RTX 3060):** `FAILED (MAE 0.2222 contaminated)` $\to$ **`PASSED`** (`181/181` full pytest green!).
  - **Regression Test:** `tests/test_paired_neural_residue_gpu_ladder.py::test_bug021_auto_neural_residue_skips_when_asa_worker_is_none` (zero-torch deterministic mock-idle-GPU check).
- **Location:** `san/hasa/orchestrator.py` (`HASAOrchestrator._run_paired_neural_residue`)

---

## `BUG-022` — `HASAOrchestrator(auto_f46_precondition=True)` transforms `X_train`/`X_screen`/`X_confirm` in `__init__` but leaves `predict*()`, `evaluate_locked_vault()`, and unstarted `SymbolicASAWorker` in raw un-preconditioned space

- **Date:** 2027-01-02
- **Branch / Base Commit:** `hasa-v1-rc1` (`193c2b07`)
- **Severity:** `P0-Silent-Inference-Mismatch`
- **Status:** `FIXED` (on `hasa-v1-rc1`)
- **Symptom & Root Cause:** When `HASAOrchestrator(..., auto_f46_precondition=True)` activated `F46RawBackgroundShellPreconditioner` (`pre.is_active == True`), `__init__` preconditioned `self.X_train`, `self.X_screen`, and `self.X_confirm`, yet `predict()`, `predict_crystal()`, `predict_composite()`, `predict_components()`, and `evaluate_locked_vault()` forwarded raw `X` / `X_test` directly to champion predictors without applying `pre.transform(...)` — and an unstarted `SymbolicASAWorker(SANSession(X_train_raw, ...))` trained in raw space while predicting on preconditioned `self.X_confirm`.
- **Fix Summary:** Added single-application `HASAOrchestrator._precondition_X()` wired through `evaluate_locked_vault()` and private `_predict_*_ready()` helpers (guaranteeing `pre.transform` runs **exactly once** — never 0× and never 2×, avoiding Gavish-Donoho double-shrinkage), aligned unstarted `SymbolicASAWorker` sessions to the preconditioned train/val space, and removed private `_gpu_probe_override` from `HASAOrchestrator.__init__`'s public signature.
- **Regression Test:** `tests/test_reasoning_helper_adviser.py::test_hasa_orchestrator_auto_f46_precondition_inference_and_vault_parity`.
- **Location:** `san/hasa/orchestrator.py` (`HASAOrchestrator.__init__`, `_sync_unstarted_asa_session`, `_precondition_X`, `evaluate_locked_vault`, `predict*`)
