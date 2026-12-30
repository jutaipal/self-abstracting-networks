# Bug-Fix Prompt: Fix `SANSession` Binary Crash, Unwired `square`/`abs_diff` Proposers, and Continuous 1D Hinge/Abs (`BUG-001`..`BUG-003`)

Work on a clean branch/worktree of `jutaipal/self-abstracting-networks` (do NOT modify `main` directly) and fix the three verified `SANSession` issues logged in `BUGS.md`:

1. **`BUG-001` (P0 Crash) — Binary `{0, 1}` targets crash `SANSession.step()`:**
   - **Where:** `san/session/engine.py:1432-1435` (`SANSession.step()` calling `evaluate_predictor_f45(..., task="auto")`) and `SANSession` fitting/prediction path.
   - **Fix:** Detect binary `{0, 1}` targets explicitly at `SANSession.__init__` (`self._is_binary_target`). Keep internal screening/confirmation statistically sound (either native logistic/Bernoulli-BCE readout + log-loss MDL bits on `val_confirm`, or signed margin screening with strictly train-fit logistic calibration populating `Prediction(mean=probs, probs=probs)` in `(1e-6, 1 - 1e-6)`). Ensure `step()`, `run()`, `predict()`, `evaluate_test()`, and `save()`/`load()` all work cleanly on binary `{0, 1}` targets with zero `ValueError` crashes.

2. **`BUG-002` (P1 Silent Blindspot) — Wire `square` and `abs_diff` into `SANSession`'s autonomous candidate proposer:**
   - **Where:** `san/session/engine.py:1015-1065` (`_propose_candidates`) and `_screen_interactions_equivariant`.
   - **Fix:** Both `square` (`x_j^2`) and `abs_diff` (`|x_i - x_j|`) are already registered in `VALID_FEATURE_KINDS` and implemented in `eval_feature_spec`, yet never proposed autonomously.
     - Add permutation-equivariant univariate screening of `square(x_j)` (ranked by `|corr(x_j^2, r_tr)|` across all `d` coordinates, independent of linear correlation so pure even-symmetric targets like $y = -x_0^2 - x_1^2$ or 6-qubit Ising $E_0(J, h_x, b_z)$ are immediately visible!).
     - Add pairwise `abs_diff(x_i, x_j)` screening inside `_screen_interactions_equivariant` when `order >= 2` (using a vectorized correlation screen across candidate coordinate pairs).
     - Ensure every new candidate pays the exact same cumulative candidate accounting and anytime Telescoping Kraft MDL gate on `val_confirm` (`kraft_alpha=0.05`).

3. **`BUG-003` (P2 Primitive Gap) — Add univariate `abs` and continuous 1D hinge (`hinge_pos`):**
   - **Where:** `san/advisers/protocol.py` (`VALID_FEATURE_KINDS` + `validate_advice_safety`), `san/session/engine.py` (`_default_struct_bits`, `make_feature_spec`, `eval_feature_spec`, `_propose_candidates`).
   - **Fix:** Add declarative `"abs"` (`|x_j|`, 6 struct bits) and `"hinge_pos"` (`max(0, x_j - threshold)` over train-only quantile knots such as `[-1.0, 0.0, +1.0]` in standardized space, 6–7 struct bits) so `SANSession` can autonomously recover asymptotically linear cusps (e.g., strong-field Ising $-|h_x|$) and continuous regime-break knees (e.g., the SPARC galaxy Radial Acceleration transition $a_0 \approx 10^{-10}\,\text{m/s}^2$) without discontinuous step jumps.

### Hard Constraints & Acceptance Tests (MUST PASS)
1. **Preserve bit-for-bit default invariance for legacy API:** Run `OMP_NUM_THREADS=4 pytest -v test_unified_self_abstractor_api.py -k default_invariance` (must remain 100% green).
2. **Add regression tests in `tests/test_san_session_and_advisers.py`:**
   - Binary `{0, 1}` end-to-end test (`run`, `predict`, `evaluate_test`, `save`/`load`, `probs` strictly in `(0, 1)`, `0` false discoveries on permuted binary null).
   - Pure even-symmetric quadratic test (`y = -x0^2 - x1^2 + eps`, `prior=None` -> achieves ID $R^2 > 0.90$ autonomously).
   - Pure relational distance test (`y = |x0 - x1| + eps`, `prior=None` -> achieves ID $R^2 > 0.90$ autonomously).
   - Continuous regime-break knee test (`y = 0.5*x + 0.5*max(0, x) + eps` and `y = -|x0| + eps` -> achieves ID & OOD $R^2 > 0.92$ autonomously).
   - Multi-seed null-control FWER test (10 seeds each on Gaussian and binary permuted labels -> `<= 5%` false discovery rate, target `0/10`).
3. **Verify zero regressions across the full suite:**
   `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 pytest -q tests/ test_unified_self_abstractor_api.py`
4. **Update `BUGS.md`** marking `BUG-001`, `BUG-002`, and `BUG-003` as `FIXED` with the exact commit hash and before/after benchmark numbers on `qm_a_ising_gs`, `chess_a_krk_depth`, `go_b_minigo_win`, and `g4_unified_planets_to_galaxies`.
