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

## UR-N01 · Evaluating a profile across completions

- **ID** UR-N01, **date** 2027-01-01, **branch/base** urHASA at e74d860.
- **Severity** P0-Crash in development. **Status** FIXED before the first implementation commit.
- **Location** san/hasa/urhasa/noisy.py:189–192, _Joint.profile.
- **Minimal reproducer** Run RobustTests.test_missing_entire_operation_and_constants in tests/test_urhasa_noisy.py. Translate port 0 on a binary carrier while a constant is entirely unobserved.
- **Observed symptom and impact** Four of nine initial tests raised ValueError outside the finite carrier during translation.
- **Root cause** Language.evaluate expects individual indices. The simultaneous evaluator supplied a tuple of indices, one per completion. The new code now calls terms.evaluate with the simultaneous environment.
- **Temporary workaround** None needed.
- **Required regression test** The missing-constant test checks a projection before any observations and a closed term after learning both constants and a pairing.

## UR-V01 · Comparing motion scores during audio export

- **ID** UR-V01, **date** 2027-01-01, **branch/base** urHASA at cbd659b0.
- **Severity** Export blocked in development. **Status** FIXED. Both demo exports reproduced exactly.
- **Location** benchmarks/urhasa/voice/recovery/finalize.py, draft lines 73–74.
- **Minimal reproducer** Compare the first record from motion.json to the dictionary returned by render.score on the same waveform.
- **Observed symptom and impact** The export raised an assertion before writing either listening file. The upstream measurements and the listening votes were already committed.
- **Root cause** The saved record includes a trial ID. The score function returns the acoustic fields alone. A diagnostic comparison on all seven trials showed precisely this one extra field and zero differences in the actual scores or PCM hashes.
- **Temporary workaround** None. Keep the integrity checks enabled.
- **Required regression test** Check the full expected record including its trial ID. Reject a wrong ID, altered measurement or different waveform hash.
- **Resolution** Validate the trial IDs, panel keys and all measured fields including the PCM hash. Import the omitted dataclasses.asdict required to serialize retry decisions, which stopped the first re-run after the comparison. tests/test_urhasa_voice_recovery.py exercises mutations of the saved ID and every score field.

## UR-C01 · Vowel context training identities

- **ID** UR-C01, **date** 2027-01-01, **branch/base** urHASA at 1b587752.
- **Severity** Development reader stopped. **Status** Fixed with approval before commit.
- **Location** benchmarks/urhasa/voice/syllables/nuclei.py, induction input.
- **Minimal reproducer** Read the top-level train index directly from hierarchy.json.
- **Observed symptom and impact** KeyError on train stopped the context probe before fitting. The earlier consonant hierarchy was complete.
- **Root cause** The preliminary study exports an index. The subsequent hierarchy stores a split flag on each panel row.
- **Temporary workaround** None.
- **Required regression test** Check the 48 derived indices in order against first.json, names and hashes against the original manifest, then each WAV digest on disk. Reject reordered, relabelled or substituted recordings.

## UR-C02 · Trimmed k-mer stream at a transition

- **ID** UR-C02, **date** 2027-01-01, **branch/base** urHASA at 28510a9a.
- **Severity** Invalid search scores in the first synthesis draft. **Status** Fixed with approval. Discarded all initial paths before listening.
- **Location** benchmarks/urhasa/voice/syllables/synth.py, build and prices.
- **Minimal reproducer** Use the line descriptor crop as the lookup table for the outgoing join after the last syllable of fitting rows 61 and 38.
- **Observed symptom and impact** The desired centers were 347 and 336 in streams ending at 344 and 333. An empty mean produced NaN and invalidated the path comparison.
- **Root cause** The line descriptor crops pauses. Its coordinates did not cover all final vowel joins.
- **Temporary workaround** None. Re-encode full frames with the frozen codebook, verify every shared symbol and reject incomplete or nonfinite costs. Rerun all routes.
- **Required regression test** test_untrimmed_join exercises complete and truncated windows. Each join requires all six crossing k-mers.

## UR-S01 · Expected error for withheld context groups

- **ID** UR-S01, **date** 2027-01-01, **branch/base** urHASA at c9c09618.
- **Severity** Test expectation only. **Status** Corrected with approval. No fitted parameter, prediction or vote was changed.
- **Location** tests/test_urhasa_voice_sharing.py:35, test_context_blocked. The function being checked is benchmarks/urhasa/voice/multisinger/sharing/derive.py:48.
- **Minimal reproducer** Give two banks identical five-row panels containing one nonzero centred response d in the first row. Compare mean error of a zero predictor with that of the aligned leave-one-row-out donor.
- **Observed symptom and impact** The new assertion failed on 12 cells, maximum difference 0.35556. Other 57 tests passed.
- **Root cause** Expected equality held only for predicting the nonzero row. In the four other folds the nonzero row is available to the donor and contributes d/4. Mean squared error is d²/4, versus d²/5 under zero and 4d²/25 when all donor rows are used.
- **Temporary workaround** None.
- **Required regression test** Check all three analytic expectations separately in each direction.

## UR-N02 · Minimum-disagreement comparison

- **ID** UR-N02, **date** 2027-01-01, **branch/base** urHASA at e2f0985.
- **Severity** P2, optional benchmark only. **Status** Awaiting approval to correct the draft.
- **Location** benchmarks/urhasa/calibration/risk.py:38 in the uncommitted comparison draft.
- **Minimal reproducer** With failure imported from benchmarks.urhasa.calibration.exact, evaluate `failure(5, 4, 1)`.
- **Observed symptom and impact** TypeError for a missing argument p. The minimum-disagreement comparison stopped at the first nonempty archive. The other experiments are independent of this baseline.
- **Root cause** The draft passed only the horizon, number of blocks and rank to the four-argument function.
- **Temporary workaround** Leave this comparator unreported. The primary rank calculation and shared-bias controls run separately.
- **Required regression test** Verify all 90 rows, including empty archives and nonzero flip rates, against a direct check of the minimum order statistic.

## UR-S02 · Vowel metric cannot validate an intact sung syllable

- **ID** UR-S02, **date** 2027-01-01, **branch/base** urHASA, 144b905a and c9c09618.
- **Severity** Evaluation scope gap. **Status** Reproduced. Added a separate joint listening check with explicit missing and uncertain attacks. Historical vowel and forced-choice scores retained under their original definitions.
- **Location** benchmarks/urhasa/voice/multisinger/model.py, spectrum and adapt.py, audit. Also sharing/attacks.py, grade.
- **Minimal reproducer** Run sharing/audit.sh after the documented replays. Mute half of each of 240 CV edits or replace the input with its bare-vowel edit before measuring the vowel. Submit isolated vowels to the six-way onset classifier.
- **Observed symptom and impact** All 240 nearest-vowel labels survive half-muting. Bare substitutions pass 211/240 and wrong consonants 222/240. Forced choice supplies an onset on all ten bare controls. The old preview varies only vowels, with two reused m attacks and an empty onset on Martin.
- **Root cause** The vowel metric uses the 48–83% region, compares vowels within the supplied onset row and never scores the initial consonant. The six-way classifier tests discrimination on recordings assumed to contain one of six attacks, with no absence class. Neither is an intelligibility test for generated CVs.
- **Temporary workaround** Reject both measures as standalone evidence of an audible consonant. Use explicit no-attack controls and score complete onset and vowel transcriptions together. The single model listener has limited reliability.
- **Required regression test** test_missing_onset_cannot_pass_joint_grade and test_falsification_controls. Keep the original reference clips and destructive controls separate.

## F45-01 · Representation and readout blindness

- **Date, branch, severity and status** 2027-01-01, urHASA, high for task acceptance. Opt-in check implemented in 81838441. Historical evaluations retain their original scope.
- **Location** san/advisers/reasoning_helper.py, audit_context, previous F45 rule near line 419.
- **Minimal reproducer** Pass only vowel accuracy, or R² = 0.9 without rare or catastrophic error fields. A missing contrast formerly gave no diagnostic. Compare the same ordered pair to its swap under a sum.
- **Observed symptom and impact** A decision insensitive to a whole class of changes could be mistaken for task success. Previously the numeric trigger required high R² and an already measured failure.
- **Root cause** No independent evidence channel for task distinctions.
- **Temporary workaround** Demand independent component scores and destructive controls. The new contrast audit and veto implement that requirement when enabled.
- **Required regression test** tests/test_f45.py exercises the adviser without R², exact collisions, tolerance and rollback.

## F45-02 · Loaded shape contract

- **Date, branch, severity and status** 2027-01-01, urHASA after 81838441, moderate, corrected before release.
- **Location** benchmarks/urhasa/voice/multisinger/f45/grade.py, model load in run. san/hasa/urhasa/f45.py, LocalContrast.measure near line 25 in 81838441.
- **Minimal reproducer** Construct the model directly from JSON fields and measure a 64 by 70 trace.
- **Observed symptom and impact** The first retrospective rollback stopped before producing grades. The fitted models and predictions were already locked.
- **Root cause** JSON restored a list where an immutable shape tuple was expected.
- **Temporary workaround and resolution** Use LocalContrast.from_dict to restore the tuple fields. Reuse the exact frozen SHA-256.
- **Required regression test** test_json_roundtrip, frozen predictions check and complete replay.

## VC-01 · Look-ahead at the end of a continuous recording

- **Date / branch / severity / status** 2027-01-01, urHASA after bb20dcd9, moderate. Corrected with approval before benchmarking.
- **Location** benchmarks/urhasa/voice/multisinger/identity/whole.py, complete and features.
- **Minimal reproducer** A candidate near frame 674 on a 678-frame trajectory with a seven-frame look-ahead.
- **Observed symptom and impact** The draft read beyond the end of a trace before rejecting its incomplete neighbourhood. The diagnostic stopped without returning a result.
- **Root cause** Vectorised conjunction evaluates all operands.
- **Temporary workaround and resolution** Require the entire window from −18 through +15 frames before indexing. No padding or extrapolation of a missing transition. Doro-nu has no qualifying change and is an explicit abstention, included in the held denominator.
- **Required regression test** test_incomplete_never_indexed exercises both edges and the last admissible frame. All 80 takes were retested.

### UR-N02 resolution · 2027-01-01

Approved and fixed on urHASA after 8b42afa. The minimum-order-statistic
call in benchmarks/urhasa/calibration/exact.py now passes p. All 90
values matched the independent minimum-survival calculation exactly.
All previous columns were unchanged. The original 71 tests and 3,420
policy replays passed. The comparator exceeded 10% risk on 52/90 rows.

## VC-02 · Spectrum endpoint, split metadata and standalone nasal

- **Date / branch / severity / status** 1 January 2027, urHASA after fa990cb7. Moderate. Three draft failures stopped before scores were published. Corrected with approval.
- **Location** benchmarks/urhasa/voice/multisinger/phrases/analysis.py (BINS), fit.py (check_split) and external.py (rotate_onsets).
- **Reproducer** Index a 513-column one-sided spectrum using a grid ending at 513. Check a dictionary of labels by iterating string keys. Rotate the consonant in a sequence with a standalone N.
- **Impact and cause** A one-past-the-end geometric endpoint, a string where the split check needed a metadata record and an erroneous assumption that every mora has a CV onset. Each raised an exception. The original external panels have no standalone N.
- **Resolution** Derive endpoint 512 from the spectrum length, verify every training key and metadata record against the complement of the held bank, and keep N fixed in the otherwise cyclic negative control. The independent full-spectrum DCT design remains primary. The geometric-grid analysis is an auxiliary run on all 80 recordings.
- **Regression** tests/test_urhasa_phrases.py covers both endpoints, mismatched metadata, a leaked row, duplicate audio, standalone nasals and unknown onsets. No silent skipping. A separate attempted branching factor of 20 exceeded urH-ASA's exact permutation budget. The study limits each search to six children and records the failed development hypothesis.
