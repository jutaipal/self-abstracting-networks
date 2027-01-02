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

### CONN-R01  ·  Fly response report variable reuse

- ID CONN-R01. Date 2027-01-01. Branch urHASA-connectome-mdl after b828fc31.
- Severity P1 export failure. Status resolved with user approval before first fly analysis commit.
- Location benchmarks/connectome_mdl/responses/fly.py, run, comparison and JSON export around lines 121–127.
- Minimal reproducer. Run the fly benchmark with the comparison vector named v inside the final comparison loop.
- Observed symptom and impact. The final correlation joined a 6,200-frame vector and an empty slice. Export stopped after CSVs were written. Fits, controls and trial predictions had already completed.
- Root cause. Python loop scope retained a short comparison vector under the name used earlier for the inverse stimulus.
- Temporary workaround. None. Renamed the comparison variable and reran. All three earlier CSVs matched byte for byte. A second run reproduced all four files.
- Required regression test. Check the stored stimulus correlation against independently resampled stimuli, require the report and compare full output hashes with a second run.

### CONN-R02 · Heading-relative evaluator batch geometry

- ID CONN-R02. Date 2027-01-01. Branch urHASA-connectome-mdl after 03af9143.
- Severity P1 for the optional heading-relative evaluator. Status resolved with user approval in the follow-up heading test.
- Location benchmarks/connectome_mdl/pathways/flight/discovery/benchmark.py, original evalbatch line 24. The approved corrected version calls heading_matrix.
- Minimal reproducer with SciPy 1.17.0. Call `Rotation.from_euler('z', np.zeros(807))` using scipy.spatial.transform.Rotation.
- Observed symptom and impact. ValueError, "Expected last dimension of `angles` to match number of sequence axes specified, got 807." The optional rolling evaluation stopped before any metrics.
- Root cause. The draft batches a single Euler axis with a flat vector. The installed implementation checks the last dimension against the number of axes.
- Resolution. Explicit (n,1) axis arrays. Reruns matched byte for byte. Independent endpoint checks agreed to within 5e-8 squared units.
- Required regression test. Compare single-row and multirow rotations with independently constructed sine and cosine matrices. Check that rotating the horizontal basis preserves total position error and does not change vertical or attitude errors.

### CONN-R03 · Archive translation scale in the optogenetic motor subset

- ID CONN-R03. Date 2027-01-01. Branch urHASA-connectome-mdl. Initial export 004b3919.
- Severity P1 for dimensional translation. Status resolved for interval displacement by velocity integration. The primary magnetic experiment, third panel and tethered study do not use these data.
- Location benchmarks/connectome_mdl/pathways/flight/discovery/matched/records_matched.py:89, motor.
- Minimal reproducer. Compare linearPosMat at 30 ms minus 0 ms to the trapezoidal integral of the measured linearVelMat over the same interval in each avgBodyAccelStruct.
- Symptom and impact. The position differences correlate closely with integrated velocity but median component ratios across groups are around 20,000 instead of one. The nominal XYZ RMSE and intercept units are invalid.
- Root cause. The exploratory loader treated the raw position field as metres following the source plotting convention. This assumption is inconsistent with the two measured channels. The archive calibration is unresolved.
- Temporary workaround. Preserve the exploratory files for audit. Exclude this secondary motor set from the brief and from all primary claims.
- Required regression test. Establish the physical conversion independently or regenerate translational displacement from the measured velocities in SI units. Compare complete intervals across all drivers and repeat held-out tests.

### CONN-R04 · Tied terms in an optional refit for the magnetic shuffle control

- ID CONN-R04. Date 2027-01-01. Branch urHASA-connectome-mdl after 004b3919.
- Severity P2 for path stability, P1 for the optional control. Status resolved for frozen replay. Fresh refits can still choose different tied terms. Exact original run reproducible.
- Location benchmarks/connectome_mdl/pathways/flight/discovery/matched/model.py:31 and uncommitted stress.py:31.
- Minimal reproducer. Refit pitch to predict angle with the chronic training set and seed 270611 using h and h[:,:,[0,1,2]] from loop.py. The arrays have equal values and different strides.
- Symptom and impact. A comparison assertion stopped the new control before reporting any permutation values. Maximum absolute MSE change 0.001364 among 130 records.
- Root cause. After residualising the clock on a four-point grid, two absolute value features have effectively tied correlations. The order of floating-point operations influences argmax between abs(time) and abs(mean2(time)).
- Temporary workaround. Exclude this additional control. Original benchmark, canonical rerun and frozen third-panel evaluation were checked separately.
- Required regression test. Reuse saved coefficients and trees, verify replay before any reassignment, then compare nulls. For a future solver update, test deterministic tie resolution across contiguous and strided inputs without modifying the historical scores.

### CONN-R03 and CONN-R04 · Approved reruns on 1 January 2027

Integrated SI velocities and independently checked sums and agreement with positions in all eight groups. Repeated all original analyses. The new stress test loads the original frozen models and checks full, own-history and linear predictions in two layouts to absolute tolerance 1e-10 before 1,999 reassignments. No refitting in this test. See matched/results/translation_checks.json and stress.json. The raw position scale and tie-breaking in fresh fits remain open.

### CONN-R05 · New finite query adapter, task count

- ID CONN-R05. 1 January 2027 on urHASA-connectome-mdl, after 72597af4.
- P2, new benchmark only. Status reported for approval.
- Location matched/trace/design.py Finite, invoked by policy. Original SAN code unaffected.
- Minimal reproducer. Call NoisyLanguage(...).plan with the new adapter on the left descending signatures.
- Impact. AttributeError on menus stopped the adaptive experiment before it emitted any result.
- Root cause. NoisyLanguage.task_count reads len(model.menus). Supplying a model.task_count attribute does not implement this convention.
- Temporary workaround. Keep the measured neural and flight analyses independent. No adaptive claim from the interrupted run.
- Regression test. Check adaptive policy cost against independent enumeration and test every path with held-out labels.

### CONN-R06 · Extra manual fixture for the left LPT49 column

- ID CONN-R06. 1 January 2027 on urHASA-connectome-mdl after 47c2aabc. P2 extra test, status reported.
- Location matched/trace/check.py draft, expected column totals. Reproduce by running the check after interventions.py.
- Symptom. Assertion on direct_A stopped the extra check before manifest export. The measured entries 48,70,3,4 sum to 125. The manual fixture expected 129.
- Root cause. A value of 8 from the next column was included instead of 4 when summing by hand. The underlying code and PDF use the original, correct counts.
- Temporary workaround. Verified the results through a separate byte comparison of repeated analyses. No claim that the extra check passed.
- Regression test. Check all four sums against independent dataframe grouping of the 14 original edges and retain total 237+15 across the two LPT49 columns.

#### CONN-R05 and CONN-R06 resolved on 2 January 2027

Authorised repair. The Finite adapter now supplies menus. Exhaustive policy costs and all conditional paths checked. Reconstructed direct_A from the raw restricted edge table and checked the entire pivot and column sums including 125. There are 13 populated entries (the earlier suggested regression count of 14 was also a manual error). All 23 original SHA-256 values reproduced. New design outputs reproduced byte for byte. Original drafts retained. No SAN engine changes.

### CONN-R07 through R09 • 2 January 2027 • urHASA-connectome-mdl after 22beb134

All three concern new optional benchmark drafts under matched/trace/blind/flight, severity P2, reported to the user for authorisation. No shared engine changes. The independent trajectory and terminal decoding tests completed.

* CONN-R07 — transfer.py line 28. Run python transfer.py results. KeyError on future_Roll, future_Pitch and future_Yaw because the NWB source names are title case while the prepared header is lower case. Stopped before modelling. No score. Verify the target headers against the extraction and every predicted rotation for held-out drivers before reporting.
* CONN-R08 — stages.py line 54. Run python stages.py with the trace output directory and results. Assertion on two allowed exposure values. In addition to 407 zero and 401 full exposures there are 180 code-50 records in the empty-vector arm only. No two-code analysis was emitted. Never aggregate code 50 into sham. Visual scores were exported before the check. Verify exposure support in every date and construct separate matched and unmatched counts.
* CONN-R09 — replay_loads.py line 29. Run python replay_loads.py with the pinned robot archive and code folder and results. ValueError at stacking two 1,212-sample baseline and two 1,191-sample stimulated wingbeats. No held-out prediction. Native published reductions are available separately. Check both side lengths within each state and the means before and after any phase alignment. Never count phase samples as independent trials.
