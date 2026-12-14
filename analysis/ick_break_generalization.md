# Ick as structural generalization breaking

A two-stage regression benchmark: learn a broad rule from an initial wake dataset, then revise it in a new wake dataset with context-specific counterexamples.

## Reproduction
From the repository root, using Node.js (no dependencies):

    node experiments/ick_break_generalization.js > results/ick_break_generalization.tsv

12 seeds x 5 change types x 2 noise conditions x 6 methods = 720 result rows. Three independent standard-normal predictors, 64 six-bit contexts, 20 contexts withheld from all training and validation. Stage 1 fits a global linear model from 16 clean observations per seen context. Stage 2 has eight training and eight independent validation observations per seen context. Noise SD .25; contamination probability .18 adds a random signed offset of magnitude 4 to both stage-2 sets. The ground-truth change domain is XOR(b0,b1) AND b2. In all non-null tasks two seen contexts outside that domain also have local exceptions. Test RMSE is evaluated analytically under independent standard-normal predictors; the held-out contexts have no local exceptions.

The supplied gate dictionary contains literals, XOR, AND, compositions, and singleton contexts. The actual change domain is in the dictionary. No oracle labels are supplied to selection. Candidate actions use a local IRLS approximation to Huber loss, then evaluate the top six proposals on actual training Huber loss with a heuristic syntax-cost penalty. Validation selects path and penalty. All structural methods can fit additive corrections; ick additionally proposes setting a rule coefficient to zero or negating it on a candidate domain. Global reverse is a single signed global update direction with step-size selection, not rule-specific gradient reversal. Additive-cheap charges the same nominal gate fee for a freely fitted correction as for an inhibitory operator, controlling for the lower penalty. No candidate can see held-out-context outcomes.

## Mean held-out RMSE (corrupt new observations)
| Change | Retain | Global refit | Global reverse | Additive | Additive-cheap | Ick |
|---|---:|---:|---:|---:|---:|---:|
| Null | .016 | .024 | .017 | .016 | .021 | .016 |
| Veto | .862 | .792 | .862 | .067 | .067 | .013 |
| Reverse | 1.727 | 1.635 | 1.727 | .063 | .063 | .014 |
| Attenuate | .516 | .462 | .502 | .070 | .070 | .070 |
| Novel | .757 | .670 | .757 | .089 | .087 | .089 |

Ick selected exactly one veto per fit on average for veto truth, exactly one reversal for reversal truth, and none on average for null or attenuation. In corrupt novel cases it selected .083 vetoes on average. For veto and reversal tasks, RMSE on the two genuine seen local exceptions was .835 for both ick and additive under corruption, versus approximately .105 for both clean. Thus retaining the broad abstraction does not automatically solve rare exception learning. For corrupt veto truth the mean cost proxies were 28.5 (ick), 41.5 (additive) and 27.75 (additive-cheap); these are heuristic charges, not measured code lengths.

## Interpretation
For a rule f and gate b, a structural update is F' = F - k b f, where k=1 suppresses and k=2 reverses. Unlike globally reversing example gradients, this preserves the old rule outside the learned domain. A freely fitted additive correction with the same features can represent the same function. The benefit in this benchmark comes from reusing the old fitted coefficient exactly, and from including that hypothesis explicitly in the candidate search. Exact suppression and sign reversal are deliberately favourable truth conditions, not evidence that these are typical in real data. A matched-cost additive control does not eliminate the predictive advantage in those two conditions.

Next: test learned continuous domains of applicability, inhibitory rules that are shared across multiple primitives, discovery of new domains without a supplied grammar, and sparse or single observations per context. Use an end-to-end trainable network and compare to matched hierarchical mixtures of experts and robust regression. Study the tradeoff between preserving supported exceptions and rejecting corrupt observations. A rule-specific contradiction should be evidence about the domain of a rule, not intrinsically evidence that a datum is unreliable.
