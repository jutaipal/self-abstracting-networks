# Open Walls (`adaptive-recursive-sgl`)

Preserved honestly in standard 5-field format for independent evaluation and follow-up missions.

---

## Wall 1 — High Upfront Counterfactual Director Training Cost (`F_dir = 1,478,170`)

- **Goal:** Reduce upfront meta-controller training work `F_dir` by ≥10× so `HASA_Adaptive_Director` remains viable under tight shared budgets (`B_ceil ≤ 500k`, matching `e27a8c94`'s `537.6k` regime).
- **Where we stopped:** Exhaustive 6-action counterfactual rollouts across 2 meta-dev seeds (16 tasks) cost `F_dir = 1,478,170` work units (`73%` of total `F_setup = 2,034,698`), leaving zero remaining budget under ceilings `≤ 1.5M` while breaking even at `H* = 19.2` vs. `Level0_4x` and `H* = 25.8` vs. `Recursive_L2_Always`.
- **Clues:** Most of `F_dir` came from running `A4_INCREASE_SEARCH` (`~72k`/task) and `A2_INTRODUCE_MEMORY` (`~46k`/task) on meta-dev tasks where base diagnostics already indicated Level-0 solved the task (`r2_cf > 0.95`) or noise null (`n_selected == 0`).
- **Likely unlock:** Selective / bandit counterfactual sampling (skipping expensive actions on obvious base-solved or null meta-dev tasks) plus tiny-graph meta-dev surrogates (`V = 8–10`, `N_g = 4`).
- **Smallest discriminating experiment:** Replace exhaustive 6-action meta-dev rollouts with gated bandit sampling on the same 2 meta-dev seeds and verify whether `F_dir` drops below `250k` while holding unseen 40-task solve rate `≥ 90%`.

---

## Wall 2 — Non-Greedy Alien Nonlinear Compositions (`M4_alien_max_depth` Solved Only 40%)

- **Goal:** Reliably recover unfamiliar depth-3/4 nonlinear graph compositions (`RELU(SUB(NBR_MAX(NBR_MAX(x0)), NBR_MEAN(x1)))`) where linear 1-op proxies explain `R² ≈ 0.78`.
- **Where we stopped:** Even `A4_INCREASE_SEARCH` (`768` GPU evals, 4-round beam) and `Oracle_Best_Action` solved `M4` on only `2/5` seeds (`40%`, mean NRMSE `0.470`), and the director often misrouted `M4` because `A4` did not consistently outperform `A0` on meta-dev.
- **Clues:** In Round 1, separate 1-op terms (`NBR_MAX(x0)` + `NBR_MEAN(x1)`) already explain ~78% of variance linearly, so greedy marginal-correlation beam seeds crowd out `SUB(NBR_MAX(NBR_MAX(x0)), NBR_MEAN(x1))` before `RELU` is applied.
- **Likely unlock:** Residual-directed beam expansion (scoring new compositions against the *nonlinear residual* `y - y_linear_1op` rather than raw `y`, or harvesting symbolic AST proposals from Fluid MLP gradient saliency).
- **Smallest discriminating experiment:** Score Round 2–4 beam candidates on `M4` by max(raw projection, residual projection after 1-op linear fit) at the exact same `B = 768` budget and check whether `M4` solve rate rises from `40%` to `≥ 80%`.

---

## Wall 3 — Ultra-Rare Localized Signal Recall Trade-Off (`H4` 60% vs. 80%)

- **Goal:** Recover 1%–2.5% support rare localized graph motifs buried below global multiplicity `tau_glob(B=2048)` without sacrificing `0%` false discovery across sparse decoys.
- **Where we stopped:** `Adaptive_Support_PermShadow_HS` rescued half of what `Global_Isotropic_HS` lost on `H4` (`0.40 → 0.60` recall, pocket RMSE `1.484 → 1.411`, `0%` FD across 20 sparse decoys), but still trailed `No_Hypersphere` (`0.80` recall, `1.299` pocket RMSE).
- **Clues:** Splitting `N_tr` 50/50 for split-half sign+magnitude verification reduces per-half active counts from `~25` to `~12`, costing a `√2` SNR penalty right at the detection boundary.
- **Likely unlock:** Leave-one-graph-out stability / cross-fitted local permutation shells (retaining `(Ng-1)/Ng` of active support per fold instead of `50%`) combined with local within-pocket variance estimation.
- **Smallest discriminating experiment:** Replace 50/50 split-half with 4-fold graph-block consistency on `H4` (`20` sparse decoys + `H5` structured noise control) and verify `H4` recall `≥ 0.80` while keeping `H4` and `H5` FD at `0%`.

---

## Wall 4 — Noisy & Continuous Multi-Register Memory Grammars

- **Goal:** Extend `A2_INTRODUCE_MEMORY` beyond clean binary masked 2-register accumulators `(X_t, Y_t)` to noisy observations, continuous-valued graph recurrences (e.g., shortest-path distance / Bellman–Ford / iterative wave states), and learned register counts (`K = 1, 2, 3`).
- **Where we stopped:** `A2` searches 343 discrete binary masked-neighbor 2-register schedules on GPU, achieving exact `0.000` NRMSE on unseen 23-node odd-cycle even-distance parity (`M2`), but assumes clean binary seed/mask channels and fixed `K = 2` registers.
- **Clues:** Continuous recurrences (`min`/`max`/`mean` over neighbors with damping or register exclusion) share the same fixed-point sweep structure on GPU, and noisy binary parity needs probabilistic / soft-thresholded register updates plus graph-swap null gating.
- **Likely unlock:** Unified typed register IR supporting both Boolean bitset registers and continuous damped-relaxation registers, with MDL-gated register addition (`K = 1 → 2 → 3`).
- **Smallest discriminating experiment:** Test noisy odd-cycle parity (`5%` label flips) plus continuous 2-register Bellman–Ford shortest-path distance on unseen shifted graphs under matched all-in cost.
