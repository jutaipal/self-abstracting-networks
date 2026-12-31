# Open Walls (`self-abstracting-lang-v2`)

Preserved in standard 5-field format for independent evaluation and next missions.

---

## Wall A — Symmetric Zero-Marginal-Correlation Nonlinear Compositions (`T5 = 0%`)

- **Goal:** Reliably discover symmetric interaction-only compositions such as `ABS(SUB(NBR_MAX(NBR_MAX(x0)), NBR_MAX(x1)))` where neither operand correlates linearly with `y` prior to applying the outer nonlinearity (`ABS`, `SQ`, `MUL`).
- **Where we stopped:** Even with `P1_5 = NBR_MAX(NBR_MAX(x0))` already discovered and seeded into Round 2, `T5_morphological_abs_transfer` scored `0/5` (`mean NRMSE = 0.654`) across all five arms because `SUB(P1_5(x0), NBR_MAX(x1))` had near-zero linear correlation with `y` and was pruned before `ABS(...)` could be applied in Round 3.
- **Clues:** Scoring intermediate candidates strictly by linear projection `|<f, r>|` is blind to even-symmetric functions (`|u|`, `u^2`). A fast nonlinear probe (e.g., `corr(ABS(f), y)`, `corr(SQ(f), y)`, or second-order Fluid MLP Jacobian saliency) immediately flags `SUB(P1_5(x0), NBR_MAX(x1))`.
- **Likely unlock:** Bidirectional Crystal–Fluid AST synthesis: score intermediate beam candidates by `max(|corr(f, r)|, |corr(ABS(f), r)|)` or harvest high-saliency input pairs directly from a 40-epoch Fluid MLP before beam expansion.
- **Smallest discriminating experiment:** Add an `ABS`/variance-lift secondary beam score on `T5` at matched `B = 340` budget and check whether `T5` solve rate rises from `0%` to `≥ 80%` while holding `T8` structured-noise FD at `0%`.

---

## Wall B — Cold Zero-Prior Alien Depth-4 Nonlinear Compositions (Part 2 `M4 = 40%`)

- **Goal:** Recover unfamiliar depth-4 nonlinear compositions (`RELU(SUB(NBR_MAX(NBR_MAX(x0)), NBR_MEAN(x1)))`) even when no morphological primitives exist in the library yet.
- **Where we stopped:** With morphological primitive `P1_5` in the dialect (Part 1 `T4`), `LangV2` solved `80%` of seeds (`NRMSE = 0.277`); without prior morphological primitives (Part 2 `M4`), cold Level-0 `A4_INCREASE_SEARCH` still solved `40%` (`NRMSE = 0.441`).
- **Clues:** On cold 12-node surrogate meta-dev graphs, 4-round beam search had higher variance than on 18-node graphs, causing the director to under-estimate `A4`'s utility relative to `A0`/`A3`.
- **Likely unlock:** Persistent cross-mission library accumulation (so once any mission discovers `NBR_MAX(NBR_MAX(u))`, future missions inherit it inside the morphological dialect) plus residual-reweighted round scoring.
- **Smallest discriminating experiment:** Run a sequential stream of unfamiliar tasks where newly discovered Level-1 primitives are added to `DialectLibrary` online (charging full discovery cost) and verify cold `M4` rises from `40%` to `≥ 80%` on the second morphological task.

---

## Wall C — Continuous Damped Fixed-Point Loops & Multi-Register Continuous Recurrences

- **Goal:** Generalize first-class `FIXPOINT` and `TWOREG_LOOP` beyond binary masked propagation to continuous damped fixed-point PDEs (e.g., Poisson/Helmholtz equilibrium `u_{t+1} = (1-α)u_t + α(NBR_MEAN(u_t) + f)`) and continuous min-plus Bellman–Ford shortest-path distances.
- **Where we stopped:** `FP2_4 = FIXPOINT(P1_1)` uses monotone binary `[0, 1]` union and achieves exact `0.000` NRMSE on unseen `11×11` connected components, while continuous PDEs (`T3`) currently use fixed-depth DAG composition `P2_4 = P1_3(P1_3(x0))`.
- **Clues:** Adding a single scalar damping parameter `alpha in (0, 1)` (fit by 1D grid/ridge on `train`) and a continuous convergence check `||u_{t+1} - u_t||_2 < 1e-4` turns `FIXPOINT` into a general Jacobi/diffusion equilibrium solver on GPU.
- **Likely unlock:** Typed `FIXPOINT` variants (`monotone_bool`, `damped_linear`, `min_plus_relax`) selected by the same confirmation MDL gate.
- **Smallest discriminating experiment:** Evaluate damped `FIXPOINT(NBR_MEAN)` on unseen 30-node Poisson equilibrium graphs shifted from 15-node training graphs against fixed-depth 4-hop diffusion.

---

## Wall D — Learned Dialect Similarity Metric & Sub-100k Upfront Setup

- **Goal:** Replace the hand-set dialect scoping radius (`dist <= 1.85`) with a learned Mahalanobis/attention similarity metric over past transfer outcomes, and push total upfront setup `F_total` below `100k` work units.
- **Where we stopped:** Selective surrogate meta-training cut `F_total` `6.91×` (`2.03M → 294k`), surviving `e27a8c94`'s `537.6k` ceiling (`10.5` solved), and `dist <= 1.85` cleanly blocked all 8 injected legacy distractors (`0%` null FD vs. `40%` unpruned).
- **Clues:** `F_dir = 257k` still reflects 2 full meta-dev seeds × 8 surrogate tasks; online contextual-bandit director updates (starting from zero `F_dir = 0` and updating weights after each solved real task!) could eliminate upfront `F_dir` almost entirely.
- **Likely unlock:** Online Thompson/LinUCB contextual bandit over the 6 remedies initialized with a tiny safety prior (`A0_STOP_LEVEL0` on zero-survivor null).
- **Smallest discriminating experiment:** Compare frozen surrogate director (`F_dir = 257k`) vs. online LinUCB director (`F_dir = 0`) across a 64-task mixed stream under `300k` and `537.6k` shared ceilings.
