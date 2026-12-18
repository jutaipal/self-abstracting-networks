# Daytime numerical representation pilots (CPT001–003)

These are small CPU experiments before a longer independent-seed evaluation.
The primary objectives are independent prediction, simplicity of the active
representation, retained prospective learning ability, and distinguishing
supported low-dimensional residual rules from sampling variation. Search
efficiency is a secondary diagnostic, not the definition of success.

All tasks use synthetic feature matrices and numerical outputs. The original
benchmark remains untouched. Python 3, NumPy, SciPy and scikit-learn are
required. The earlier primitive_transfer directory supplies shared code.

From this directory:
```sh
OPENBLAS_NUM_THREADS=1 python selector_pilot.py --out selector_results
OPENBLAS_NUM_THREADS=1 python wake_memory.py --first 68502 --seeds 8 --out wake_results
OPENBLAS_NUM_THREADS=1 python residual_proposals.py --out proposal_results
```

`runs.tsv` is the per-seed ledger and `means.tsv` is the grouped arithmetic
mean. `manifest.json` records the conditions. The three pilots contain 282,
512 and 384 method-condition runs, respectively, not 1,178 independent datasets.
Independent seeds are disjoint across pilots. The reported error is positive
mean squared error against the noise-free held-out target, not error on
training data or noisy-label MSE.

## 1. Conservative selection, previously frozen rule (CPT001 stress test)

Six fresh seeds (68401–68406), 48 input columns, 350 target train observations,
200 validation observations, 2,000 source observations, noise SD 2.5.
Compare the method-selection rule already in primitive_transfer/night.py
with the earlier unrestricted adaptive selector, fixed guarded-private model,
and direct raw-feature baselines.

| Method | Shared | Mixed | Unrelated |
|---|---:|---:|---:|
| Target raw elastic | 5.779 | 8.405 | **1.095** |
| Target raw ridge | 5.762 | 8.141 | 1.510 |
| Continuous private | 2.570 | 4.572 | — |
| Unrestricted adaptive | 0.855 | 5.329 | 1.130 |
| Conservative adaptive | 0.750 | 1.819 | 1.114 |
| Fixed guarded private | **0.674** | **1.451** | 2.878 |

The conservative selector improves mixed predictive error markedly and
selects a direct target-only model on all six unrelated tasks (five linear,
one elastic). But the fixed guarded-private model is better in shared/mixed;
conservatism is not a reliable guarantee against spurious individual terms:
mixed null pairs with estimated magnitude above 1 average 21.5 for the
conservative selector vs 16.33 for unrestricted and 13.17 for fixed guarded.
Do not use the predictive improvement as evidence of mechanism specificity.
Keep the previously frozen night protocol rather than tuning it to this pilot.

## 2. Prospective learning: dormant bank versus irrevocable deletion (CPT002)

Learn unknown overlapping groups from 1,900 source observations and select a
4/6/8-group bank on 500 independent source validation observations using
prediction loss plus a small group-count charge. Compress an initial task using
700 training and 250 validation observations, selecting at most two learned
groups and a low-order polynomial predictor. Group identities and coefficients
are not supplied to learners. At the wake stage, refit from 80 or 200 new-task
observations, with 100 new validation and 1,800 independent test observations.
The train sizes are nested; stage2 labels from the old task are not retained
or replayed. Test data is never used to select candidates.

The conditions are repeated task, changed pair of groups with marginal signals,
two entirely different groups with a joint-only interaction, and unrelated raw
feature effects. The frozen representation never accesses inactive groups;
local search adds/removes/replaces at most one group per move (up to two moves);
coordinated search allows both to change together. Train loss ranks proposals;
up to three challengers and the incumbent enter validation in each round.
Use the simplest candidate within one paired standard error of the best,
accept an edit only if its mean paired validation improvement exceeds both
0.003 and its estimated standard error. Include unguarded, exhaustive,
dense static bank, and directly trained raw-feature controls. One-SE is a
heuristic: repeated use of validation does not offer formal error control.

Exploratory smoke: seed 68501. Reported results: eight subsequent seeds
68502–68509; noise SD 1.5. Mean independent prediction error at 80 new training
observations:

| Method | Repeat | Replacement | Joint only | Unrelated |
|---|---:|---:|---:|---:|
| Frozen | 0.267 | 8.249 | 15.732 | 1.655 |
| Local | 0.267 | 0.197 | 12.684 | 1.605 |
| Coordinated | 0.267 | 0.197 | 0.303 | 1.588 |
| Exhaustive | 0.267 | 0.197 | 0.303 | 1.306 |
| Dense bank | 3.578 | 1.927 | 1.538 | 1.612 |
| Raw elastic | 4.340 | 4.703 | 16.250 | 0.516 |
| Raw ridge | 4.468 | 4.626 | 15.514 | 0.989 |

At 200 observations, joint-only local error is 13.354 versus 0.067
for coordinated; the dense bank yields 0.540. Coordinated represents both
required groups for all eight seeds at both sample sizes (matched post hoc
with membership Jaccard >0.5). It has six target coefficients including the
intercept and about 12.4 active membership links, as opposed to 30.1 target
coefficients and 37.4 active links for dense bank at n=80. It additionally
retains 25 dormant links. Total proxy is therefore 43.4 vs 67.5, not 18.4 vs
67.5. This proxy is not bit-level MDL; representation parameters and graph
links have different storage costs. Shared source fitting cost is reported
separately in time and not included in estimated wake operations.

Result: a small active model need not throw away reusable directions. A joint
change can avoid an intermediate unsupported one-group state. This is a
controlled example of a coordinated representational jump, not general proof
of escaping optimization minima. The unrelated condition is a clear negative
control and calls for target-only fallback or novel primitive discovery.

## 3. Residual-moment proposals rather than fitting all alternatives (CPT003)

Eight fresh seeds (68510–68517) under the same CPT002 synthetic task family.
Before fitting new configurations, compute the incumbent training residual.
Rank a subset by the sum of squared normalized residual correlations with
its member terms (main terms only, or main plus square and cross terms).
Fit only its top three proposed subsets and the current subset. Compare with
random selection of three, marginal-only proposals, full train-fit ranking,
local search and frozen. Candidate rank uses only training observations.
Validation rule and subset capacity match CPT002. Source and test costs are
excluded from approximate operation counts; counts reflect dominant fit and
ranking work, not measured hardware FLOPs. The moment methods' extra
incumbent fit for recovering the residual is included in their operation proxy.

| Method | Joint-only n=80 error | Both groups (of 8) | Candidate fits | Ops proxy |
|---|---:|---:|---:|---:|
| Frozen | 16.705 | 0 | 1 | 5,883 |
| Local | 15.282 | 1 | 11.5 | 58,054 |
| Random | 11.405 | 2 | 4 | 17,575 |
| Marginal moments | 2.055 | 7 | 4 | 32,361 |
| Joint moments | 0.241 | 8 | 4 | 42,441 |
| Full train-fit rank | 0.241 | 8 | 22 | 96,975 |

At n=200 joint-moment and full train-fit ranking still select the same
successful solution (error 0.093 avg; both groups 8/8). Marginal moments
have error 4.692, illustrating why stronger marginal evidence alone is not
sufficient for pure joint rules. At n=80 replacement error is 0.300 for both
moment methods and local, but 5.247 for random. Every method preserves the
repeat task (0.256); none has a suitable group mechanism for unrelated effects.
Random proposal uses less work per candidate and is a fit-budget, not exact
operation-budget, control.

This test was designed after inspecting CPT002, then run on fresh seeds.
The chosen generator favors low-order group compositions and the bank is
very small. The ranker still considers all pairs, so it is not a general
subquadratic mechanism-learning algorithm. No comparison with a neural
network is claimed in this pilot. These findings justify a harder test,
not a universal solution.

## Next small tests

1. Contradiction versus noise: alternate repeated, noisy, legitimately changed
   and returning tasks; measure false edit rate, recurrence of bad states,
   retrospective and future error. Compare bank retention, deletion, and
   contextual rejection-memory on matched storage.
2. Test unknown nonlinear compositions and weak joint terms, including
   partially wrong/shared source banks. Allow raw direct-feature fallback
   and independently supported residual particulars. Freeze on one seed set,
   report separate fresh seeds.
3. Compare at equal active complexity and then equal total storage including
   dormant structure, and count all amortized source + wake operations to a
   specified independent prediction / structural recovery criterion. No
   post-hoc test-set selection. Preserve failed runs.
