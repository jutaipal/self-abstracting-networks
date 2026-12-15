# Joint feature discovery versus sequential subtraction (2026-12-15)

Motivation: a fitted dominant feature can absorb overlapping minor features. Subtracting its fixed estimate distorts their shapes and amplitudes. Separate **proposal of feature identities** from **joint estimation of contributions**. Simultaneous proposal is not the same as simultaneous fit: sequential proposal followed by joint fit can also work. Test both. A lower predictive error does not imply a correct decomposition.

## Reproduce

    node experiments/shard_joint_peaks.js 20 > results/shard_joint_peaks.tsv
    node experiments/shard_joint_diverse.js 16 > results/shard_joint_diverse.tsv
    node experiments/shard_joint_triples.js 12 > results/shard_joint_triples.tsv

1200 + 1120 + 384 = 2704 recorded evaluations; seeds 0–19, 20–35, 36–47. All synthetic profiles, 61 bins in [-5,5], Gaussian independent noise SD .8 per observation; disjoint discovery and confirmation mean profiles, same data for all methods within a seed. Ground truth evaluated noiselessly, no ground-truth-based model selection. Dominant amplitude 1, center jitter, width ~1.15, intercept .1. Moderate shoulder amplitude .28 at distance 1.15, width ~.48; weak .12; triple has additional .17 shoulder opposite side at distance 1.05, width ~.42. Null one symmetric component; asym one asymmetric Gaussian (left/right width .82w and 1.18w). Most shoulder and triple profiles have one true local maximum; weak all one. Matched count: one-to-one assignment maximizing number matched within .4 center and .55 absolute log width tolerance; amplitude not evaluated. Exact recovery = correct component count and all components matched. NN-LASSO count is number of nonzero dictionary atoms, not number of biological features; matching can be satisfied by one among many redundant atoms. Asymmetric control match uses mean width, not exact shape. 

Common candidate grid 33 centers x 6 widths =198 positive Gaussian atoms. All component-model methods start with one symmetric model and an independently evaluated asymmetric alternative; fit amplitudes and intercept, refine centers/widths by local coordinate descent. Independent confirmation requires paired SSE gain >2.326 SE, known SE = 2*sigma/sqrt(n)*norm(prediction difference); sequentially compare two then three components. This is a fixed-model one-sided prediction gain test conditional on discovery, but confirmation reuse (including shape choice and two-vs-three) means no guaranteed 1% familywise model-selection error. Not an MDL criterion; local optimization not globally converged. Search budgets differ. Common shape family deliberately limited; true asymmetric model is present but optimization is approximate, so false splits may arise as n grows.

- Frozen subtraction: add Gaussian matched to residual, fix previous shapes AND amplitudes, refit intercept and new contribution.
- Iterative joint refitting: same residual proposal, jointly fit all amplitudes and refine all shapes after each addition; no irreversible subtraction.
- Peak-joint: propose candidate centers from local positive maxima of a multiscale Gaussian curvature response on original signal, include neighboring grid centers/all widths, fit pairs and triples jointly. Response is heuristic finite-grid curvature, not a significance test for each peak. Top 6 pair fits seed triple search; refine top 4 triples. This does not exhaust all triples. 
- Grid-joint: same joint search over all grid centers, no peak prerequisite.
- Diverse grid/peak: retain best pair per quantized center pair, top 20, and best triple per quantized center triple, top 10. Reduces redundant starting hypotheses.
- NN-LASSO: coordinate descent nonnegative L1 regression over same Gaussian dictionary with normalized atom penalty, 32 sweeps per regularization value, warm path [8,4,2,1,.5,0] times known discovery SE, choose by independent validation MSE. Zero penalty included, not all selected fits necessarily sparse. No continuous shape refinement or deblending of nearby active atoms. Solver optimality not verified. Better baseline needed with refitted clustered components and joint nonlinear multistart optimization.
- Direct triple: enumerate triples in coarse subset (width .5 or 1.3, centers spaced >=.5), analytic positive linear least-squares score, top 12 distinct center bins refined. Does not require a preferred pair; final model size still chosen sequentially on validation. This is an approximate joint search, not proof of global optimum.

## Pilot 1 (20 seeds), n=1024, MSE / exact component recovery

| task | frozen | iterative refit | peak joint | grid joint |
|---|---:|---:|---:|---:|
| shoulder | .000690 / 5% | .000109 / 95% | .000121 / 90% | .000143 / 85% |
| weak | .000238 / 10% | .000213 / 15% | .000230 / 10% | .000222 / 10% |
| triple | .001086 / 20% | .000254 / 65% | .000178 / 15% | .000195 / 5% |

Joint prediction often improves, but a two-component approximation to the three-component curve can have lower variance and predictive error while giving wrong identities. Frozen subtraction seriously distorts components. At n=1024 null extra atoms in 1/20 peak/grid cases, 0/20 frozen/refit; asym extra atoms in 15% refit, 25% peak joint, 20% grid joint, 0% frozen (the model may still have shape/location mismatch).

## Pilot 2 (16 fresh seeds), n=1024, MSE / exact recovery

| task | frozen | iterative refit | peak joint | diverse grid | NN-LASSO MSE |
|---|---:|---:|---:|---:|---:|
| shoulder | .000643 / 0% | .000082 / 100% | .000086 / 87.5% | .000082 / 100% | .000123 |
| weak | .000234 / 0% | .000199 / 12.5% | .000223 / 6.25% | .000222 / 12.5% | .000116 |
| triple | .000999 / 18.75% | .000210 / 68.75% | .000172 / 6.25% | .000159 / 25% | .000133 |

NN-LASSO has ~25 active atoms for weak, 24.1 for triple, 12.8 for symmetric null. The 2 or 3 actual components have at least one nearby matching atom on average, but this is not meaningful exact recovery given the redundant support. NN-LASSO better predictive error for weak and triple in this run; explicit component models much smaller. Diverse search modestly improves triple identity vs standard grid, but not vs iterative refit.

## Pilot 3 (12 fresh seeds), n=4096

| task | iterative refit MSE / exact | diverse grid | direct triple | NN-LASSO MSE |
|---|---:|---:|---:|---:|
| weak | .000035 / 83.3% | .000060 / 83.3% | .000025 / 83.3% | .000031 |
| triple | .000033 / 100% | .000103 / 8.3% | .000072 / 50% | .000038 |

Direct triple partially overcomes pair-seeding limitation, not consistently superior to iterative joint refit. At n=4096 all methods remain vulnerable to approximate shape fitting: 6/12 asymmetric single-component trials split under each tested explicit joint model (iterative refit, diverse grid, direct triple). Null extra components 0/12 iterative refit vs 1/12 diverse/direct. More evidence can expose numerical model misspecification, not necessarily biological components. Component count alone cannot be a proxy for truth. No claim that simultaneous proposal is inherently superior.

## Implications

**Never freeze and subtract a dominant estimate as a permanent representation.** Treat proposals as hypotheses on original data. Joint estimation with refitting of all overlapping contributions is supported by this benchmark. Use both raw multiscale shoulder proposals and residual proposals, retain diverse competing joint decompositions, allow coordinated addition/removal of atoms, then refit jointly. Unresolved shoulder should be provisional, not lost from memory. Detectable physical identity requires sufficiently independent feature shapes, data and appropriate model family; predictive fit can be excellent even when decomposition is not identifiable. Evaluate both prediction and component recovery, plus null and misspecification tests. Next implement a shared proposal pool with non-greedy selection of cardinality, exact/stronger joint optimizer and a third untouched validation stream, plus a model for feature-specific context-dependent activity across replicate assays. Multiple environments with differing mixture weights may separate features whose single averaged landscape is ambiguous. Real motifscan extension needs explicit generative background and correct joint count likelihood; neural application needs actual joint nonlinear updates, not irreversible residualization. These are one-dimensional synthetic tests, not changes to motifscan C or general neural training.
