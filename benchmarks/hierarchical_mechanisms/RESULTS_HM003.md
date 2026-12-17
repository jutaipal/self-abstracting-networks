# HM003 completed: conditional particularisation of hierarchical rules

Four new seeds 53001–53004 at each sample size; 5 conditions, 40 condition-size-seed datasets; 14 methods each (560 evaluations). [Successful Node execution](https://github.com/jutaipal/self-abstracting-networks/actions/runs/50152143506). Full artifacts include edit traces and per-seed metrics; summaries [600](hm003_summary_n600.tsv) and [2400](hm003_summary_n2400.tsv). Source and conditions were committed before execution. Same seed IDs across sample sizes but training/validation are not nested. Target validation 800 in both conditions; model selection sees those observations but no target truth table. Unseen means zero target *training* observations, not necessarily zero validation support.

## Pure hierarchy

| Method | IID MSE 600 | Unseen MSE 600 | IID MSE 2400 | Unseen MSE 2400 |
|---|---:|---:|---:|---:|
| Unpooled ridge |5.545499|8.421385|3.623876|8.423061|
| AB families, separate C |1.760647|3.688728|.489525|1.521028|
| AB then C families |.505777|.833783|.139548|.354572|
| Target-only joint grouping |.688272|1.444516|.083844|.123527|
| Matched-evidence source+target joint grouping |.428871|.583353|.100654|.205771|
| Oracle memberships |.428871|.583353|.074487|.109549|

At 600, sequential transfer outperforms target-only joint fit but not the matched-evidence joint fit, which matches oracle aggregate risk. At 2400 target-only joint fit beats sequential transfer and shared joint fit. No evidence of a universal sequential optimization advantage; sharing structural knowledge and appropriate model capacity matter.

## Structured exceptions

Five A/B identities have context-family-specific membership overrides; label each affected triple as exception only if its truth changes. No true edit labels supplied. Model tests local conditional reassignment, retains original membership elsewhere, jointly refits all means. Four-seed means:

| Method | IID MSE 600 | Exception MSE 600 | IID MSE 2400 | Exception MSE 2400 |
|---|---:|---:|---:|---:|
| Independent ridge |5.583533|9.248939|3.638757|8.505512|
| AB then C |1.313031|12.936860|.877827|12.540769|
| AB then C + individual shrinkage |1.227559|12.861234|.737033|12.175912|
| Target-only joint grouping |2.643941|9.112369|.373875|4.322095|
| Source+target joint grouping |1.114576|12.904472|.449721|9.458442|
| Conditional edits after sequential learning |.690821|7.896375|.219469|3.118518|
| Conditional edits after joint fit |.672535|8.403524|.241080|2.425569|
| Adaptive selection |.655176|8.013442|.215681|3.202583|

Relative to matched-evidence joint fit, conditional edits after joint fit reduce IID MSE 39.7% at 600 and 46.4% at 2400, exception MSE 34.9% and 74.4%. At 2400 edits after sequential fit improve IID relative to target-only joint fit by 41.3%. Unseen-triple MSE for conditional edits after joint fit 1.296464 and .530770 respectively vs joint unedited 1.717688 and 1.101730. The oracle groups comparator knows base memberships but not overrides and is not a true full-structure oracle in this condition.

## Negative controls
Random independent exceptions: edits do not consistently help; at 2400 exception MSE remains ~29–31 and independent ridge ~12, despite overall IID benefit from family pooling. No-context-sharing: adaptive backs off to AB-only (IID 1.766070 and .418780 vs forced hierarchy 2.805123 and 1.835352). Unrelated: adaptive IID 5.638152 and 3.752758 vs independent 5.638152 and 3.653820. Pure hierarchy edits slightly worsen overall IID. Hence need selective revision; do not infer an arbitrary unobserved exception. Reused validation makes selection heuristic; no calibrated FDR, no independent confirmation, no continuous full Tucker or overlapping-family comparator, no neural net or sequence discovery. Group labels are disjoint and rank-stratified at generation to ensure common anchors; this makes family identification easier than arbitrary random structure. Source and target are already noisy direct contrasts, not raw expression. This is evidence for local conditional abstraction/particularisation in this model family, not a demonstrated new general learning principle.

Next: strict unseen across all evidence, common/nested sample sweeps, per-edit precision and true support, continuous overlapping groups, independent confirmation and biological sequence-to-expression adaptation. Preserve useful global abstractions while letting supported conditional counterexamples trigger local reassignment.
