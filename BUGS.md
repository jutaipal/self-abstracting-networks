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

## UR-ONE-01 · Composition benchmark adapter

- **ID** UR-ONE-01, **date** 2027-01-01, **branch/base** urHASA-training-loop at 86c66f6.
- **Severity** Blocks standalone rerun. **Status** Fixed after approval in the benchmark only.
- **Location** benchmarks/urhasa/compose_one/compare.py:20 and the original research drafts now in memory.py:14 and infer.py:126.
- **Minimal reproducer** Run numeric.py, run.py calibrate and run.py score in sequence. The source compiler and the matrix mixer are covered by test_evidence.py.
- **Observed symptom and impact** The standalone scoring path could not load the saved numerical fits. A separate prototype stopped on unary negation of a formal polynomial and returned a vector instead of task-by-rule probabilities. The prior numerical results used the independent audit entry point.
- **Root cause** The source producer and consumer used different keys. The local adapter assumed a unary special method on formal polynomials and expected the SAN mixer to preserve array shape.
- **Temporary workaround** The independent audit regenerated evidence and used one-dimensional probability vectors. It remains an optional cross-check.
- **Required regression test** Check the two record schemas and conflicting inputs, negation on scalars, arrays and generators, shape and value preservation, then verify all manifests using the standalone command.

## UR-ONE-02 · Replaying a confidence boundary

- **ID** UR-ONE-02, **date** 2027-01-01, **branch/base** urHASA-training-loop at 5f6639d.
- **Severity** Small discrepancy in a secondary metric. **Status** Adapter uses the original accumulator and order.
- **Location** benchmarks/urhasa/compose_one/infer.py, compose and posteriors.
- **Minimal reproducer** Seed 84312, repeated ports, seventh input (12,16,−1), output −64, assignments 57 and 267. Use the plain frequency prior.
- **Observed symptom and impact** One question in the wide condition gave a maximum probability of 0.9 in the draft and 0.8999999999999999 in the numerical reference. The reversed-frequency confident-error rate differed by 0.004838 on that question. The top choice and unique-identification result were unchanged.
- **Root cause** Coefficient order and row-wise summation differed from grid order and grouped accumulation. The values straddled the ≥0.9 threshold.
- **Temporary workaround** None. Retain the original threshold and reproduce its floating-point convention. This is a replay convention, not an exact mathematical comparison with 9/10.
- **Required regression test** Replay both assignments from their archived input, then compare the full score vector on every replicate.

## UR-GR-01 · Import order in the grammar test

- **Date and branch** 2027-01-01, urHASA-training-loop from b9a07ec. Low severity, fixed.
- **Location and reproducer** benchmarks/urhasa/grammar_one/induce.py lines 15–16 before repair. Run python -m unittest -v verify_grammar in that directory with the repository root on PYTHONPATH.
- **Impact and cause** Prepending compose_one to sys.path made the earlier one.py shadow the local adapter. The test import failed. Loading the local module first temporarily avoided this. Source and comparison helpers now have explicit package names.
- **Regression** Run verify_grammar with and without preloading one, compare all primary and follow-up results byte for byte.

## UR-GR-02 · Rank of the optional dense control

- **Date and branch** 2027-01-01, urHASA-training-loop from b9a07ec. Low severity, fixed.
- **Location and reproducer** Optional follow-up draft, now grammar_one/context_control.py. In induce.fit_forms use the first 48 rows of np.indices((4,)*3).reshape(3,-1).T.
- **Impact and cause** Rank 29 of 35 stopped only the optional control. Four values per variable cannot identify degree four. The original run excluded it. Reuse the full-rank replication design on the same bank without relaxing the rank check.
- **Regression** Verify both ranks and integer predictions for all 36 and 900 cases and 16 held-out rows per function.

## UR-BR-01 · Probe identity in the optional parent-specific stress comparison

- **Date and branch** 2027-01-01, urHASA-training-loop after 80fef18. Secondary control only, pending.
- **Location and reproducer** benchmarks/urhasa/grammar_one/branch/transfer.py, policies and run. In the grammar_one directory run python -c "from branch.transfer import run; run('stress')".
- **Impact** The frozen-question assertion stops for 85501/0. Two of 16 stress histories have different choices. Primary and replication agree throughout. The independently scored stress decisions in stress.py use the frozen selection and remain valid.
- **Cause** Ranking within each parent avoided a function shared with a chain where possible. Ordering parents by margin omitted the global preference for an unaliased candidate. In 85501/0 it selects alias 24063 instead of 4153. In 85503/1 it selects alias 23915 instead of 17247.
- **Temporary handling** Exclude only the extra stress transfer comparison. Do not disable the assertion or expose additional answers.
- **Regression needed** Enforce unaliased preference across parents before margin, then verify exact query and input agreement for all 48 histories and unchanged outputs for the first two cohorts.

### UR-BR-01 resolution, 2027-01-01

The parent policy now prefers unaliased requests before comparing separation margins. Reran all three cohorts and the complete independent audit. All 48 input and tree identities matched the frozen choices, the original transfer files were byte-identical, and the two new stress files also reproduced exactly. No test remains excluded.

## UR-SH-01 · Standalone control panel generation

- **Date and branch** 2027-01-01, urHASA-training-loop after 84b88c8. Optional follow-up, pending.
- **Location and reproducer** A three-operation draft calls grammar_one/data.py past(85803,0,abc) to get input coordinates with only three coefficient rows.
- **Impact and cause** The earlier sampler also evaluates the historical four-operation task, raising IndexError at operation 3. No independent three-operation dataset was collected. This does not affect the four-operation experiment.
- **Temporary handling** Keep that draft outside the scored pipeline. The separate retrospective experiment projects a measured four-operation panel onto three sites and explicitly withholds the calibration bank from testing.
- **Regression needed** Sample coordinates independently of operator count. Verify the original four-operation coordinates, full rank, a genuine three-operation history and disjoint tests.

### UR-SH-01 resolution · 1 January 2027

The sampler now draws coordinates from the two observed task counts without consulting any operation table. The three-operation run has 60 histories and a rank-35 design. The 16 original four-operation histories and fits replay byte for byte. The 22 independent three-operation schedules induce the same 94 profiles and pass 1,598 held-out transfer cases. See sharing/test_sampler.py.

## UR-IN-01 · New one-shot runner handoff

- **ID, date, branch and severity** UR-IN-01, 2027-01-01, urHASA-training-loop at 9d8ef56, optional runner blocked. Correction pending.
- **Location and minimal reproducer** From benchmarks/urhasa/grammar_one with the repository on PYTHONPATH, run `nohup python -m incomplete.transfer score`. See incomplete/transfer.py at run_bank and sharing/transfer.py:32.
- **Symptom and cause** The optional in-memory handoff sends a tuple to a check against a JSON list. The reader stops at equality. Elementwise audit of all 6,048 resets found zero discrepancies.
- **Temporary workflow** Use the original discovery ledger convention with `incomplete.checkpoints collect` and `incomplete.checkpoints score`. The unmodified evaluator checks each reset and scores all eight banks. The separate fit command is unaffected.
- **Required regression** Compare both modes against the same ledger, preserving strict equality. Require identical raw outputs and summary after correcting the optional handoff.

## UR-IN-02 · Draft assertion on the fixed policy

- **ID, date, branch and severity** UR-IN-02, 2027-01-01, urHASA-training-loop after 43c576a, unpublished audit draft only, low, pending.
- **Location and minimal reproducer** Draft incomplete/tests.py:105 attempted `derived['off']['model']['label']['fixed']` on the learned model.
- **Symptom and cause** KeyError. The explicit switch model stores a field here, whereas the empirical method saves the C++ proof rows.
- **Temporary workflow** Keep the draft out of the suite. The direct ledger audit verified 752 group assignments and 6,048 resets. Independent pairwise enumeration in test_implications.py derived every valid batch count, including 272 at size nine.
- **Required regression** Check the empirical proof and ledger together without relying on the explicit switch model's schema.

## UR-IN-03 · Optional witness export

- **ID, date, branch and severity** UR-IN-03, 2027-01-01, urHASA-training-loop after ea20d4f, low, unpublished JSON exporter pending.
- **Location and minimal reproducer** Draft incomplete/witness.py:50 called fit.save with a tuple containing NumPy int64 values in the positive outcome list. Equivalent minimal call is json.dumps([(np.int64(1),)]).
- **Symptom and cause** TypeError after all 752 classifications. No additional JSON export. The default JSON encoder requires built-in integers.
- **Temporary workflow** Use the original four-site profiles stored in checkpoint.json. test_witness.py checks every observation and independently tests each witness against the 92 alternatives. No additional export needed for reproduction.
- **Required regression** Round-trip the two positive signatures and every scalar, verifying identity against the saved profiles.

### UR-IN-01, UR-IN-02, UR-IN-03 resolved · 1 January 2027

On urHASA-training-loop after fdd08c2, the authorized replay normalized the in-memory reset vectors to lists, retained trial-to-reset references, checked the empirical fixed cost in proof row 1, and converted the NumPy signatures to native integers before witness export. Both scoring routes give byte-identical summaries, rows and arrays and identical parsed ledgers. The regression compares all 6,048 resets, both positive signatures and every four-read outcome against 752 observed profiles. Both export and proof audits are now included. All 38 benchmark and 35 SAN tests passed. See incomplete/REPAIRS.sha256.
