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
- **Status:** `FIXED` (on `san-red-plenty-bugfix`, verified 88/88 pytest + `default_invariance` green)
- **Fix Summary & Post-Fix Impact:** Wired permutation-equivariant univariate `square(x_j)` screening into `SANSession._propose_candidates()` and vectorized pairwise `abs_diff(x_i, x_j)` screening into `_screen_interactions_equivariant()`, strictly gated on `val_confirm` Kraft MDL (`NullFD = 0` across all null runs!).
  - `qm_a_ising_gs` (blind): `ID RMSE 0.345 -> 0.082` (`R² 0.022 -> 0.945`, `r_BB 94.7% -> 1.0%`)
  - `chess_a_krk_depth` (blind, real UCI KRK): **`ID RMSE 1.904 -> 1.439` (beats MLP `1.545`!), `OOD RMSE 2.697 -> 1.790` (beats MLP `2.531` by 29%!)**, `r_BB 22.3% -> 5.8%`
  - `phys_a_mechanics` (blind): **`ID RMSE 0.423 -> 0.298`, `OOD RMSE 3.669 -> 2.476` (matches MLP `2.452`!), `r_BB 0.8% -> 0.00%`**
  - `astro_a_sdss_photoz` (blind, real SDSS): **`ID RMSE 0.026 -> 0.024` (beats H0 `0.025` & MLP `0.035`), `r_BB 3.3% -> 0.00%`**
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
- **Status:** `FIXED` (on `san-red-plenty-bugfix`, verified 88/88 pytest + `default_invariance` green)
- **Fix Summary & Post-Fix Impact:** Registered and wired `"abs"` (`|x_j|`) and `"hinge_pos"` (`max(0, x_j - q)` over train-only scale-invariant quantile knots `q25/q50/q75`) in `san/advisers/protocol.py` and `san/session/engine.py`.
  - `g4_unified_planets_to_galaxies` (blind, with marginality rule): autonomously discovered `+0.814*log10_gbar + 0.673*abs(log10_gbar)` (`ID RMSE 0.1403 -> 0.1352`, **`OOD LSB dwarfs 0.2298` beating Published MOND/RAR `0.2304`!**).
  - `g3_galaxies_sparc_rar` (blind, with marginality rule): **`ID RMSE 0.1817 -> 0.1793`** (beats pre-fix AND MLP `0.1897`), OOD recovered `0.3098 -> 0.2775`.
  - `g2_planets_trajectories` (blind): `ID RMSE 0.0032 -> 0.0026`, **`OOD RMSE 0.0247 -> 0.0173`** (beats Newton `0.0201` & MLP `0.0724` by 4.2×!).
  - **Marginality safeguard (`BUG-003b`):** `hinge_pos(j, knot)` is now only proposed once `linear(j)` is already active, eliminating flat-wall left-tail OOD collapse.

---

## `BUG-004` — `KantorovichNovozhilovAbstractor.revise_on_new_batch()` raises `KeyError` on unseen `context_id`

- **Date:** 2026-12-30
- **Branch / Base Commit:** `san-red-plenty-bugfix` (base `f08de11`)
- **Severity:** `P2-Numeric/API`
- **Status:** `OPEN`
- **Location:** `san/hasa/reversible_abstractor.py:484` (`KantorovichNovozhilovAbstractor.revise_on_new_batch`)
- **Minimal Reproducer:**
  ```python
  import numpy as np
  from san.hasa import KantorovichNovozhilovAbstractor
  rng = np.random.default_rng(0)
  X = rng.normal(size=(200, 4))
  y = (X[:, 0] > 0).astype(float)
  kn = KantorovichNovozhilovAbstractor().fit({"ctx_a": (X[:100], y[:100])})
  kn.revise_on_new_batch("new_ood_ctx", X[100:], y[100:])  # KeyError: 'new_ood_ctx'
  ```
- **Root Cause:** `revise_on_new_batch` indexes `self.contexts_[context_id]` directly without supporting registration of a newly encountered OOD context (or raising an informative `ValueError` listing known contexts).
- **Suggested Fix:** Either allow `revise_on_new_batch` to initialize an unseen `context_id` from the closest existing cluster centroid (then run the Novozhilov split gate cleanly), or add an explicit `register_new_context()` method and raise a descriptive `KeyError`/`ValueError` guiding callers.
- **Required Regression Test:** `tests/test_reversible_abstractor_hasa.py` test verifying unseen OOD context registration/adaptation without crashing.
- **Location:** `san/advisers/protocol.py:55-69` (`VALID_FEATURE_KINDS`), `san/session/engine.py:64-155` (`_default_struct_bits`, `make_feature_spec`, `eval_feature_spec`).
- **Observed Symptom & Quantitative Impact:**
  - **Unified 14-Decade Gravity (`g4_unified_planets_to_galaxies`, Planets + SPARC 153 Galaxies):** `SANSession` only has discontinuous step `threshold` (`I(x > t)`) and quadratic `pos_part_prod`. Supplying generic 1D continuous hinges `max(0, x - t)` allowed SAN to autonomously discover the exact Newtonian-to-galactic transition knee ($a_0 \approx 10^{-10}\,\text{m/s}^2$, slope `0.991` above $\to$ `0.555` below, Solar System RMSE `0.040 dex`).
  - **6-Qubit Ising OOD (`qm_a_ising_gs`):** Without `abs(x)` (`|h_x|`), quadratic `-h_x^2` diverged on strong fields (`OOD RMSE 0.733` vs. MLP `0.074`), whereas true $E_0 \sim -|h_x|$ is piecewise-linear asymptotically.
- **Root Cause:** `VALID_FEATURE_KINDS` includes `square`, `threshold`, and `pos_part_prod(i, j)` (bilinear hinge), but omits univariate `abs` (`|x_j|`) and continuous 1D hinge (`hinge_pos`: `max(0, x_j - t)`).
- **Required Regression Test:** Unit test verifying exact recovery of a 1D broken power-law / piecewise-linear knee $y = x - 0.5\max(0, -x)$ and $y = -|x_0|$ with $R^2 > 0.95$ on ID **and** OOD, plus `0` false discoveries on permuted null.
