# Can a graph learner take a shortcut in training time?

## Fixed pilot design

Record this plan before scoring. The primary question is whether a change in the order of calculation recovers exactly the same solution as an exhaustive search, more quickly. A separate question is whether this solution transfers to new graph structures. This is a small supervised program search, with an explicit prior about the form of a rule. It cannot by itself establish spontaneous abstraction in a neural network.

### Visible to every learner

Each observation gives a new graph on 128 nodes, a start node, eight binary flags and one noisy destination. Four edge colours each specify a permutation during training. Every flag independently fires with probability 1/12. A rule follows one fixed sequence of colours of known length. A candidate may switch to a second sequence when one flag fires. All methods receive this same family and length, 96 training and 64 validation observations, and no hidden identities, path traces, test pairs or clean destinations. Replace the destination by a uniformly chosen node in 15% of training and validation observations. The learner sees no noise indicator.

### Evaluator only

Use seeds 18101–18112, with independent random streams for rules, data, method initialisation, timing order and tests. Draw a fresh pair of distinct words and hidden flag per task. The general and exceptional words can share colours. Run these six conditions on every seed.

- A switch between routes, at lengths 4, 6 and 8. The length-8 switch is primary.
- A single length-8 route with irrelevant flags. Count false exceptions.
- Random labels with no rule, length 8. Count non-abstentions.
- A length-8 switch trained and validated only on commuting cyclic shifts. Many colour orders agree on every such graph. Test transfer where order matters.

For each fitted rule, evaluate on 96 new permutation graphs and 96 new graphs with many-to-one transitions. For a switch, evaluate the same starts with the causal flag forced off and on separately. On a single rule, evaluate a randomly designated irrelevant flag both ways. Test graphs and interventions become available only after fitting. Node identities and edge maps are fresh for each observation. Report exact route and flag recovery as well as endpoint accuracy. Count a switch as solved only with exact structural recovery and at least 95% accuracy in each of the four test cells. Abstentions count as misses on signal cases. Report null behaviour separately.

### Methods and decision

1. Exhaustive search with shared forward prefixes, retaining all training hits.
2. Split every word in half. For each example, trace the first half forward and the second half backward from the **observed training label**. Join meeting nodes within the same example. Compare every training vote with exhaustive search.
3. Local search from four random starts on all rows and on each active flag group. Make four rounds of parallel one-symbol edits, retaining all proposals for final scoring.
4. Draw as many random proposals as the local method attempts, then apply the same scoring.

For any proposed vocabulary, optimise the common and conditional route by training hits. Ties favour the lowest word index, then the lowest flag index. Require at least four extra training hits and two net extra validation hits to accept a switch. Otherwise retain the best single route. Abstain if the retained model matches fewer than 25% of validation rows. All thresholds are fixed. No oracle stopping or selection on test.

Time training and validation through the final decision, including proposal generation, graph inversion, scoring and any pruning. Exclude data generation, scoring by the evaluator and verification of the implementation. Rotate method order randomly. Report paired timings, failures and the size of the search. One CPU process and one BLAS thread. A faster failed model does not count as a shortcut. Timings are specific to the implementations and machine.

### Before a larger claim

For a future blind challenge, separate development and evaluation by **rule family**, graph size and source, in addition to seeds. Reserve unseen transformations, near-symmetries, conflicting rare exceptions, distractors that reverse and tasks where no simplification is safe. Freeze code and budgets before revealing fresh private seeds. Include a strong direct solver, equally informed gradient baselines where applicable, random edits and unrestricted longer training. Charge for learning a transformation library across tasks and report its amortised cost. Use an independent evaluator for final scoring. A public pilot becomes development data once its results are visible.
