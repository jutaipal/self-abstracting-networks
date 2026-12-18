# CPT001 initial results — 18 December 2026

Final Python CPU runs: 10 seeds (68101–68110), three conditions, two target training-noise replicas per seed, 60 condition/seed/replica datasets and 880 method-dataset results (528 retest + 352 fresh), no NaN/Inf. The earlier exploratory 528 rows used the original solver cap and fewer diagnostics; retained separately, not counted as another independent replication. Source and validation labels fixed across replicas. Six retest seeds include the smoke seed; four fresh seeds were untouched when final protocol was set. Unit tests: paired replica invariants, exact raw-scale ridge, learned membership bound, Hungarian oracle match, exact prediction-change formula. Noise decomposition identity max absolute error 7.2e-15. No neural training in this environment. Selected elastic net fits in final runs used <=188 coordinate sweeps, no convergence warnings on final runs. Runner CPU smoke and identical-command skip/resume tested on 68201, 16 rows retained with no duplicates. Python source compiles; GPU path not runtime-tested because PyTorch unavailable.

## Fresh cohort (4 seeds × 2 label replicas per condition)
Mean excess risk and representation complexity proxy. Complexity = nonzero target output coefficients (incl intercept) + nonzero numerical source representation weights + binary membership links; links and weights counted separately in TSV. Not equivalent bit counts.

| Method | Shared risk | Mixed risk | Unrelated risk | Shared complexity | Mixed complexity |
|---|---:|---:|---:|---:|---:|
| Target raw quadratic ridge | 3.456 | 5.127 | .680 | 1177 | 1177 |
| Target raw elastic net | 3.476 | 5.314 | .467 | 288.9 | 293.9 |
| Target linear | 6.167 | 8.606 | .366 | 49 | 49 |
| Continuous source pool + guarded private | .989 | 1.230 | 1.417 | 405.8 | 372.4 |
| Discrete hard pool | .147 | 5.836 | 3.779 | 69.25 | 81.75 |
| Discrete overlap pool | .147 | 2.021 | 3.779 | 69.25 | 83.75 |
| Guarded private | .147 | .558 | 1.455 | 69.25 | 93.25 |
| Revised pool + guarded private | .147 | .771 | 1.290 | 69.25 | 91.88 |
| Unrestricted adaptive selector | .147 | 2.635 | .373 | 69.25 | 93.50 |
| True grouping (no private oracle) | .135 | 2.020 | n/a | 65 | 74 |

Fresh source hard/overlap in shared: mean matched primitive Jaccard .923 and subspace alignment .938 versus known hidden structure; not exact identification on every seed. In mixed, overlap alone Jaccard .719 versus .533 hard and risk 2.021 versus 5.836. Guarded private correction improves accuracy without claiming accurate identification of all membership or private interaction terms.

### Increased statistical accessibility
Strict unseen means zero joint target train AND validation observations. Count of recovered nonzero truth pair contrasts (signed amplitude within 0.5–1.5×), replicated panels count repeated seeds twice and are NOT independent biological/statistical replicates. On the four fresh shared seeds, both guarded/discrete pool and oracle recovered 122/122 strict-unseen pair instances; continuous-private 121/122; raw sparse and ridge 0/122. Mixed guarded 164/166; continuous-private 160/166; both target raw controls 0/166. For unrelated strict-unseen target pairs, all methods 0/10. The primitive representation makes combinations predictable by sharing target evidence across other combinations. This is shared-rule inference, not recovery of an arbitrary independent unobserved coefficient. Source observations have no target pair contrasts. Across all ten seeds guarded shared 290/290 and mixed 438/452 (counts are panels × replicas).

### Noise and unsupported effects
Fresh shared conditional training-label-noise variance: raw ridge .9206, raw elastic .9924, continuous-private .2363, guarded .1358; mixed .7663/1.2452/.2224/.1869 respectively (raw elastic 1.2452). Shared mean null-pair terms with absolute predicted contrast > 1: raw ridge 56.88, raw elastic 38.75, continuous-private 22.38, guarded .12; mixed 49.38,37.75,22,4.88. This threshold is descriptive, not FDR. Conditioning on fixed source/inputs/validation does not isolate design noise, deterministic model bias, or source estimation variance.

Mixed target-private main contrast MSE improves 6.733 (overlap) to .881 (guarded private) on fresh seeds. Private-pair location MSE is still 21.97, roughly raw target ridge 21.93; cannot claim recovery of rare arbitrary exceptions. Group-only oracle isn't full truth. Revision lowers mixed group-only risk 2.021 -> 1.823 but lowers strict-unseen recovery (164/166 overlap -> 145/166 revised) and guarded private alone is better than revision+private. This is a substantive negative result: target-specific reassignment may damage reusable general rules while fitting target evidence, especially low support.

### Validation-selection failure and night hypothesis
Six retest seed means guarded .152/.498/1.221 (shared/mixed/unrelated); unguarded adaptive .157/.685/.359. On fresh mixed, adaptive chooses unguarded private on four of eight runs and guarded on three, revised private on one, with risk 2.635 vs 0.558 for guarded. On fresh unrelated it chooses target-only in all eight, risk .373 vs target linear .366. The broad validation selector can be too opportunistic on scarce data. For untouched NIGHT seeds 68301+, compare a **new conservative selector** (exclude high-variance unrestricted private and standardized raw quadratic paths; within a paired one-standard-error heuristic of best validation choose smallest real-coefficient count, then link count). This is a practical heuristic, not formal inference; no result claimed. Still retain the unrestricted selector for comparison.

Typical fresh guarded counted fit operations ~8.7e7 (shared), ~9.4e7 (mixed) versus raw ridge ~2.81e9 and continuous-private ~5.9e7/~5.4e7. These are approximate implementation-specific dominant-operation estimates, not hardware FLOPs; eigen estimates and coordinate sweeps may disproportionately count dense controls. Compute is not the research objective. Prediction and representation complexity are.

## Interpretation
A stronger mechanistic demonstration than the old explicit-feature benchmark: unknown source primitives learned from noisy scalar-valued feature contributions across multiple outputs permit lower-dimensional target interactions and predictive generalization to strictly unseen combinations. But this remains a generator aligned with the pooling hypothesis; existing supervised dictionary-learning/sparse/low-rank methods share similar principles. Not proof of novel algorithmic superiority, autonomous neural rewrites, or real-world performance. Main objectives remain independent prediction, supported reduction of representational complexity, and preserving private exceptions; test these with new source/target families, shifted tasks and guarded reversible rewrites.
