# Bidirectional structural plasticity: fracture and merge

## Experiment
[Split/merge implementation](../experiments/ick_split_merge.js), [1344 rows](../results/ick_split_merge.tsv); [context-gated selection](../experiments/ick_context_gate.js), [192 rows](../results/ick_context_gate.tsv).

Run with Node.js from the repository root:
    
    node experiments/ick_split_merge.js > results/ick_split_merge.tsv
    node experiments/ick_context_gate.js > results/ick_context_gate.tsv

12 seeds x 4 tasks x 2 noise conditions = 96 paired settings. Six binary context variables, 64 contexts, 16 withheld throughout. The original global scalar coefficient is fitted from 256 clean observations and then frozen. Each subsequent phase has eight training and eight validation observations per seen context, Gaussian noise SD .25, optional 18% independent signed contamination of magnitude 4. Phase 1 has a hidden contradictory subgroup (XOR of bits 0 and 1 AND bit 2), scattered suppression exceptions among seen contexts, both, or neither. Phase 2 restores the original general rule. Phase 2 uses new observations, not cumulative evidence; it represents a changed environment.

Candidate splits are single-bit predicates and pairwise XOR predicates. Tree search uses a top-three beam, depth at most three, robust Huber loss and heuristic description cost. Leaves inherit, suppress or reverse the old coefficient. Some families permit local exceptions. The root is no longer an active prediction node after a split; the children share the frozen coefficient. Revision compares retaining an existing subtree against collapsing and regrowing it; no-merge forbids collapse of existing splits. Reset starts from the root each phase. Fixed-hybrid uses bits 0,1,2 in order (favourable to this target) and allows local exceptions. Random uses an equal-size bank of random masks plus local exceptions. Local-only can also choose a global state.

Context gate selects among local, adaptive, fixed-hybrid and hybrid families using two folds of seen contexts, then refits on all seen contexts. Independent within-context validation selects the penalty; all final test contexts remain untouched. Context gate resets the topology each phase and is not itself a persistent graph revision method.

## Mean held-out RMSE, 18% contamination, phase 1
| Method | Intact | Hidden | Mixed | Scattered |
|---|---:|---:|---:|---:|
| Local | .008 | 1.476 | 1.478 | .011 |
| Fixed-hybrid | .008 | .008 | .288 | .124 |
| Adaptive | .008 | .008 | .542 | .472 |
| Hybrid | .008 | .008 | .513 | .220 |
| Random | .008 | 1.772 | 1.901 | .273 |
| Context gate | .008 | .008 | .386 | .068 |

Context gate selects local in 10/12 scattered runs, adaptive in 11/12 hidden runs, fixed-hybrid in 7/12 mixed runs. The favourable fixed hierarchy remains best on mixed truth. Hidden truth: hybrid averages 3.5 terminal domains before restoration, 1 after restoration; no-merge retains 3.5 despite equal prediction RMSE .008. Mixed hybrid averages 4.417 before restoration, 1 after; no-merge retains 4.417. Reset matches hybrid in these data. No advantage of persistent topology over reset established.

## Interpretation
An exact fracture is f*1_S = sum_i f*1_{S_i} for a disjoint partition. Counterexamples then modify individual applicability states, not the continuous coefficient. The reverse operation merges equivalent sibling domains. The proposed search is an approximation to choosing a compact partition with residual exceptions, not an unrestricted discovery of mathematical operations. Candidate grammar contains the true predicate, costs are proxies, scattered exceptions are deliberately restricted to observed contexts, corruption is independent, and restoration is complete. There is no demonstrated end-to-end neural or general real-data advantage. Next: continuous and learned predicates; evidence retention and partial restoration; exact reverse split/merge moves on overlapping DAGs; compare against equivalent direct gated rule fitting and cost-matched decision trees. 
