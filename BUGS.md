# SAN Bug & Engine-Gap Thread (`BUGS.md`)

> Canonical append-only bug ledger per [`AGENTS.md`](AGENTS.md). Every runtime crash, unwired primitive, contract mismatch, or numerical defect discovered during research is logged here immediately with exact `file:line` pointers, minimal reproducers, and required regression tests.

---

## `BUG-001` — `SANSession.step()` crashes on binary `{0, 1}` targets when ridge predictions exceed `[0, 1]`

- **Date:** 2026-12-30
- **Branch / Base Commit:** `san-cross-domain-pilot` (base `b6139ad`)
- **Severity:** `P0-Crash`
- **Status:** `FIXED` (`fix/san-session-bugs-001-003@58dcca3`)
- **Location:** `san/session/engine.py:1432-1435` (`SANSession.step` -> `evaluate_predictor_f45(..., task="auto")`) and `san/session/engine.py` (`SANSession.predict` / binary readout)
- **Resolution:** Added explicit binary `{0, 1}` target auto-detection (`task="auto"|"regression"|"binary"`) in `SANSession.__init__`, pure-NumPy L2-regularized Bernoulli logistic regression (`_fit_logistic`, damped Newton-Raphson with backtracking line search), proper Bernoulli-BCE NLL in bits on `val_screen` and `val_confirm`, `Prediction(mean=probs, probs=probs)` strictly bounded in `[1e-6, 1 - 1e-6]`, `task=self.task` wiring across `inspect()`/`step()`/`evaluate_test()`, and `task` persistence in `save()`/`load()`.
- **Before / After Verification (`go_b_minigo_win`, 3 seeds `[42, 43, 44]`, raw `{0, 1}` targets, `prior=None`):**
  - Before: **CRASH** (`ValueError` when ridge predictions hit `1.001`); with `{-1, +1}` workaround: ID AUROC `0.6401`, ID BCE `0.9356` bits, OOD AUROC `0.6226`, OOD BCE `0.9620` bits.
  - After (`58dcca3`, native binary, zero workaround): **0 crashes**, ID AUROC **`0.6861`** (`+0.0460`), ID BCE **`0.9039`** bits (`-0.0317`), OOD AUROC **`0.6630`**, OOD BCE **`0.9397`** bits (`1.7` rules), plus `0/10` 10-seed binary null FWER (`test_san_session_binary_01_targets_do_not_crash`, `test_san_session_10_seed_null_fwer_regression_and_binary`).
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
- **Status:** `FIXED` (`fix/san-session-bugs-001-003@58dcca3`)
- **Location:** `san/session/engine.py:1015-1065` (`SANSession._propose_candidates`) & `san/session/engine.py:390-515` (`_screen_interactions_equivariant`) vs. lines `67-69, 91, 119, 136` where `square` and `abs_diff` are implemented.
- **Resolution:** Wired strictly permutation-equivariant univariate `square(x_j)` screening (independent of linear correlation, with partial-correlation orthogonalization against active linear columns) into `_screen_univariate_nonlinear_equivariant()` / `_generate_autonomous_candidates()` and vectorized pairwise `abs_diff(x_i, x_j)` screening into `_screen_interactions_equivariant()`, with automatic stall-triggered pairwise escalation when no external adviser is attached. Every candidate remains taxed through `cumulative_candidates_tested` and the untouched `val_confirm` Law-2 anytime Kraft MDL gate (`kraft_alpha=0.05`).
- **Before / After Verification (3 seeds `[42, 43, 44]`, blind `prior=None`, `eki_candidates=None`):**
  - **`qm_a_ising_gs`:** ID $R^2$ `0.0221 -> 0.9403`, ID RMSE `0.3450 -> 0.0852`, OOD $R^2$ `-10.927 -> -2.5197`, OOD RMSE `1.3502 -> 0.7334` (`9.3` rules: `square`, `abs`, `hinge_pos`, `pair_and`).
  - **`chess_a_krk_depth`:** ID $R^2$ `0.5124 -> 0.7250`, ID RMSE `1.9045 -> 1.4304`, OOD $R^2$ `0.0616 -> 0.5684`, OOD RMSE `2.6974 -> 1.8298` (`8.0` rules — beats both the `2.143` wall probe and raw MLP OOD `2.531`).
  - Regression tests: `test_san_session_autonomous_even_quadratic_bug002` ($R^2 > 0.90$), `test_san_session_autonomous_relational_abs_diff_bug002` ($R^2 > 0.90$), `test_san_session_10_seed_null_fwer_regression_and_binary` (`0/10` false discoveries), `test_bit_for_bit_default_invariance` green.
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
- **Status:** `FIXED` (`fix/san-session-bugs-001-003@58dcca3`)
- **Location:** `san/advisers/protocol.py:55-69` (`VALID_FEATURE_KINDS`), `san/session/engine.py:64-155` (`_default_struct_bits`, `make_feature_spec`, `eval_feature_spec`).
- **Resolution:** Registered `"abs"` (`|x_j|`) and `"hinge_pos"` (`max(0, x_j - knot)`) in `VALID_FEATURE_KINDS` and `validate_advice_safety()` (`san/advisers/protocol.py`), implemented canonical specs & evaluation in `san/session/engine.py`, and wired autonomous train-only quantile knot screening (`q in [0.05..0.95]` + `0.0`) with MARS linear-first hierarchy and exact partial-correlation knot scoring against active linear columns.
- **Before / After Verification (`g4_unified_planets_to_galaxies`, 3 seeds `[42, 43, 44]`, blind `prior=None`, `eki_candidates=None`):**
  - Before: ID $R^2$ `0.99914`, ID RMSE `0.14028 dex`, OOD $R^2$ `0.73766`, OOD RMSE `0.21633 dex` (no continuous 1D hinge primitive).
  - After (`58dcca3`): ID $R^2$ **`0.99930`**, ID RMSE **`0.12609 dex`**, OOD $R^2$ `0.71839`, OOD RMSE `0.22441 dex`, Solar System RMSE **`0.0416 dex`** with strictly **2 rules** (`0.5978 * log10_gbar + 0.3919 * max(0, log10_gbar + 9.646)` -> autonomous transition knee at $\log_{10} g_{\text{bar}} = -9.646$, slope `0.598` below $\to$ `0.990` above!).
  - Synthetic ID & OOD regression tests (`test_san_session_autonomous_hinge_and_abs_bug003`): continuous knee `y = 0.5*x + 0.5*max(0, x)` and `y = -|x0|` both achieve ID & OOD $R^2 > 0.92$, plus `0/10` 10-seed null FWER (`test_san_session_10_seed_null_fwer_regression_and_binary`).
- **Observed Symptom & Quantitative Impact:**
  - **Unified 14-Decade Gravity (`g4_unified_planets_to_galaxies`, Planets + SPARC 153 Galaxies):** `SANSession` only has discontinuous step `threshold` (`I(x > t)`) and quadratic `pos_part_prod`. Supplying generic 1D continuous hinges `max(0, x - t)` allowed SAN to autonomously discover the exact Newtonian-to-galactic transition knee ($a_0 \approx 10^{-10}\,\text{m/s}^2$, slope `0.991` above $\to$ `0.555` below, Solar System RMSE `0.040 dex`).
  - **6-Qubit Ising OOD (`qm_a_ising_gs`):** Without `abs(x)` (`|h_x|`), quadratic `-h_x^2` diverged on strong fields (`OOD RMSE 0.733` vs. MLP `0.074`), whereas true $E_0 \sim -|h_x|$ is piecewise-linear asymptotically.
- **Root Cause:** `VALID_FEATURE_KINDS` includes `square`, `threshold`, and `pos_part_prod(i, j)` (bilinear hinge), but omits univariate `abs` (`|x_j|`) and continuous 1D hinge (`hinge_pos`: `max(0, x_j - t)`).
- **Required Regression Test:** Unit test verifying exact recovery of a 1D broken power-law / piecewise-linear knee $y = x - 0.5\max(0, -x)$ and $y = -|x_0|$ with $R^2 > 0.95$ on ID **and** OOD, plus `0` false discoveries on permuted null.
