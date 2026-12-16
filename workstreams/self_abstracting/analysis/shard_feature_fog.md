# Feature-aware climbing through a nuisance fog, hard logic gates and opportunity memory (2026-12-16)

## Hypothesis

For a conditionally active, orthogonal mechanism with coefficient a and active probability p, the globally averaged squared loss reduction is approximately p*a^2 (with the conditional second moment of the dose/feature as a multiplier). If |a_j| ~ j^-alpha and p_j ~ j^-beta, global importance ~ j^-(2alpha+beta). An arbitrarily weak or rare feature is not necessarily unsupported. A nuisance correlation can dominate a finite global prediction improvement. However in the simple iid correctly specified model the likelihood-ratio/statistical score for adding a single feature is proportional to n*loss_gain/sigma^2, so significance alone does not magically change feature ordering. The extra principle being tested here is conditional evidence and reproducibility across environments. A model can be optimal for an observed prediction distribution yet miss the generating mechanisms or fail in a changed distribution. Stable confounding remains unidentifiable without further assumptions, independent variation or intervention. A hard OR is appropriate for alternative enabling conditions, AND for a mechanism requiring both inputs; dose-dependent strength is distinct from availability.

## Reproduction and artifacts

    node experiments/shard_feature_fog.js 96 > results/shard_feature_fog.tsv
    node experiments/shard_logic_dose.js 64 > results/shard_logic_dose.tsv
    node experiments/shard_gated_memory.js 96 > results/shard_gated_memory.tsv

13,824 + 55,296 + 98,304 = 167,424 recorded evaluations (not independent replicates). Full first experiment committed; aggregate TSV for second and third, full per-seed rows reproducible from the source. First attempt to upload the larger logic TSV failed with transport error, reran deterministically and committed source+summary. No actual deep network, raw biological data or nonlinear learned feature discovery in these pilots. Gaussian coefficient sufficient-statistic simulations, not general raw-data regression. Same feature dictionary and observed gate status for feature-fog competitors. Truth and environment shift specified by simulation only. Thresholds heuristics, not FDR guarantees. No web-derived biology claims.

## 1. Feature fog

96 seeds, 48 contexts, 112 candidate mechanisms, 32 true with coefficients +/-2.4*j^-0.65. Strongest 4 always available; others active in max(4,round(48*(4/j)^1.25)) distinct contexts. Candidate context support is union of two binary switches, with both-on as well as one-on conditions; available support and context dose d in [.5,1.5] supplied to ALL methods, not discovered. Context-specific signed slopes observed independently at SE 2/sqrt(n), n=64,256,1024 per context; separate confirmation stream with same underlying slopes. Equivalent to ideal orthogonal coefficient observations, not a full sample design (especially when n is smaller than number of active features). Candidate nuisance modes 32..79 have random context-specific slopes = common signed .38 + independent N(0,1) per active context in fog/stable_proxy. In stable_proxy four of these instead have common signed .65 across all active contexts. Clean has no nuisance. No correlated predictors or learned proxies: nuisance means structured measurement/association terms with changing slopes, independent basis directions. Test distribution retains true mechanisms and removes nuisance, using same available context/dose pattern. Population squared errors exclude iid observation noise; train MSE includes context-specific nuisance that shared-slope predictors cannot explain.

All methods fit same dose-normalized pooled coefficient b=sum(d*y)/sum(d^2) on discovery. Global gain=sum(d^2)*b^2/48. Global_32 top 32, global_matched top same number as feature_evidence, global_cv chooses prefix length maximizing independent confirmation gain, global_significant uses same replication z thresholds as feature_evidence without stability test, all unfiltered. Feature_evidence requires absolute discovery z>3.5 and signed confirmation z>2.5, AND within-active-context heterogeneity Q=sum((y-d*b)/SE)^2 <= df+3*sqrt(2df)+6. Q threshold heuristic conservative chi-square approximation; no causal guarantee, assumes correct dose family and stable slope. Feature-climb ranks accepted candidates by same global gain; trajectory at budgets 4/8/16/24/32. Thus actual difference is admissible support, not better optimizer. This orthogonal toy makes global greedy ranking the optimal fixed-cardinality training objective; it is not a nonconvex hill-climbing trap demonstration. The feature-aware objective intentionally values stability and true-mechanism recovery. A suitably specified environment-aware global objective could do the same.

Fog at n=1024 (means across 96):
| Method | True /32 | Weakest 16 | False | Same-context MSE | Nuisance-free MSE |
|---|---:|---:|---:|---:|---:|
| Global top32 | 10.115 | 0 | 21.885 | 26.273 | 4.736 |
| Global matched | 10.115 | 0 | 21.875 | 26.274 | 4.735 |
| Global CV | 32 | 16 | 47.271 | 24.871 | 5.184 |
| Global significance | 32 | 16 | 45.990 | 24.871 | 5.184 |
| Feature evidence | 31.990 | 15.990 | 0 | 30.045 | .00268 |
| All | 32 | 16 | 80 | 24.873 | 5.187 |

At n=256 feature evidence 30.156 true (14.177 of weakest 16), 0 false, nuisance-free MSE .02129; matched global 9.656 true, 20.5 false, MSE 4.667. Clean n=1024 global top32 exactly all true, zero false, MSE .00270; feature evidence 31.979 true, zero false, MSE .00354. No universal advantage. Stable_proxy n=1024 feature evidence 31.958 true and 3.990 false (all stable proxies), nuisance-free MSE .996; global CV 32 true and 47.635 false, MSE 5.714; top32 9.521 true and 22.479 false, MSE 5.250. Under matched cap32 feature climb 28.010 true and 3.990 false, MSE 1.019. The stable proxies are deliberately observationally indistinguishable from genuine features, so cannot be rejected by stability. The test shows the danger of optimizing same-context loss under context-changing nuisance, not proof that general statistical learning fails to learn causal systems.

## 2. Boolean gates and dose

64 seeds x 32 mechanisms x 3 regimes x 3 sizes x 3 methods. Coefficients 2.4*j^-0.65, alternating signed, truth gates from OR, AND, XOR, A, B, always, first 12 OR plus additional ORs. Dose levels .25,.75,1.5; linear d or saturation d/(.5+d) alternating by rank. Same candidate functions supplied, choose gate+dose by independent validation weighted squared error; coefficients fit on discovery. Additive control has linear dose times intercept+A+B (cannot express OR saturation in availability); lookup fits independent coefficient per 12 state/dose combinations; missing cells default zero due ridge. This is a comparison of inductive biases, not a comparison to a strong MLP or universal function model. True gates not supplied, family is. Counts balanced n each, rare-overlap off state 4n, A-only and B-only n, both-on n/32; missing-overlap both-on zero. SE 1.5/sqrt(count). Equal-weight population MSE over 12 states and separately both-on dose levels. Logical best and best different gate compared by weighted confirmation SSE difference >2.326 times known noise SE, heuristic since same validation chooses them; not calibrated posterior/confidence. A missing overlap gives OR and XOR exactly equivalent on observed states; arbitrary tie-break favors OR because candidate ordering. Do NOT report 100% apparent OR accuracy for missing-overlap as discovery. All missing-overlap OR cases correctly flagged ambiguous by this gap heuristic.

OR cases n=1024:
| Observations | OR recovered | Dose family recovered | Gate passes gap check | Logic MSE | Additive MSE | Lookup MSE |
|---|---:|---:|---:|---:|---:|---:|
| Balanced | 99.71% | 99.02% | 89.26% | .000218 | .041306 | .002176 |
| Rare overlap | 88.28% | 97.56% | 32.52% | .002714 | .115745 | .018380 |
| Missing overlap | unidentifiable | 97.46% | 0% | not evidence of learned OR | .130367 | .122874 |

Both-on MSE rare overlap logic .009949, additive .430515, lookup .068668. Most logic gates remain provisional under rare co-activation even though forced best often correct. Dose score conditional on correct gate not separately measured. Can use exact Boolean operators in forward graph, differentiable dose and amplitude paths; structural gate discovery can use separate conditional evidence, not necessarily gradients through discrete operators.

## 3. Alternating gates and memory

96 seeds, 32 true/32 null features, 128 phases cycling deterministically through 16 contexts. First four always on, others have two uniformly drawn distinct contexts (OR). Every active context has dose [.5,1.5], independent Gaussian slope means SE 1.5/sqrt(128), confirmation independent. Same support supplied, no nuisance beyond Gaussian. Stationary or sign flip of true ranks17..32 after phase64. Cumulative evidence (no forgetting), clock_decay (multiply all historical stats by .85 each phase), active_decay (same discount only when gate active), active_ledger (active discount, hysteresis: demote only when active evidence abs z<1.5, accept abs z>3.5 and confirmation signed z>2.5). Discounted evidence z uses effective discounted evidence mass rather than exact weighted noise variance (intentionally ageing evidence heuristic), no explicit change-point reset. No claims of calibrated sequential tests. Reactivation MSE is pre-update coefficient error on currently active non-common true features, averaged per phase; not only first phase after an inactive period. Forgotten count previously detected true currently absent. Prediction can be evaluated only within actual gate, but report coefficient error across all true mechanisms as well.

Stationary phases97–128 means:
| Method | True retained /32 | Dormant retained | Forgotten | Reactivation MSE |
|---|---:|---:|---:|---:|
| Cumulative | 32 | 24.50 | 0 | .001234 |
| Clock decay | 10.85 | 5.26 | 19.04 | .140031 |
| Active decay | 31.73 | 24.26 | .232 | .002328 |
| Active ledger | 31.96 | 24.47 | 0 | .001753 |

No false features for any in these simulations. Switch phases97–128: cumulative 17.53 retained, reactivation MSE .06356; clock 10.84/.14029; active decay 18.48/.04884; ledger 18.68/.04934. None fully recovered changed features; cumulative best stationary, active discount modestly better under change. Absence of opportunity is not contradiction, and global cumulative memory is already an effective control when stationary. Explicit conditional change detection and resetting/competing hypotheses needed for switched features. Do not claim ordinary deep nets must forget or that ledger is always better.

## Architecture and next experiment

Maintain reusable primitive identities, a distinct hard availability/logic DAG and continuous dose law. Store per-feature active support, effect and uncertainty, per-context consistency, dormant status, and conflicting/alternative gate hypotheses. Prioritize discovery/retention by replicated conditional evidence instead of unconditional loss reduction; compute mixture weights jointly only after proposal. Keep weak provisional candidates and dormant supported mechanisms (no negative evidence when inactive). Forget or revise only from informative opportunities; preserve competing stable proxies as observationally supported, not label them causal. Global prediction objective still useful for weights and calibration, but not the sole definition of feature existence. Use explicit interventions or context changes to identify mechanisms, and compare alternative conditional gates using informative on/off patterns. High-dimensional search still unsolved: sparse staged shard proposals from shared TF primitives and coordinated interaction jumps, compact sketches rather than enumerating all pairs. Need nonlinear raw-input experiments with correlated proxies, hidden gates, matched capacity and context-aware ERM/invariance baselines, interventions/held-out contexts, and proper familywise or FDR calibration. Then integrate into actual neural learning and real binding/expression data.
