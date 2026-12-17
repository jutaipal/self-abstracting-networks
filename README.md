# Self-abstracting networks

**Learning should recursively construct and revise the representation in which further learning occurs.** The goal is better prediction through low-dimensional general rules and supported particular mechanisms, rather than memorisation of high-dimensional sampling noise.

## Why

Real systems such as sequence-to-expression regulation contain many mechanisms with long-tailed (often power-law) importance. Strong signals and sampling noise can obscure rare features: the *fog of war*. Correct abstraction can reduce the dimensionality and variance of subsequent discovery, while incorrect abstraction can hide genuine distinctions.

## The learning spectrum

- **Features-first:** discover supported computational identities, then jointly fit their contributions.
- **Holistic climbing:** jointly optimise feature identities and weights in a fixed representation.
- **Self-abstraction:** the middle ground. Interleave learning, feature extraction, and coordinated graph reconstruction, during training or post hoc.

Learning generates its own guardrails. New features can strengthen, polish, extend (buff), chip away, fragment or reassemble old features. A statistically supported counterexample (*ick*) triggers reconsideration, not automatic deletion. Even the core of an established feature must remain revisable.

## Proposed mechanism

1. Discover supported features; jointly fit their contributions.
2. Reassess residual evidence, including inside established feature boundaries.
3. Propose reversible abstraction or particularisation; temporarily expand the graph if necessary to preserve existing computations while changing representation.
4. Confirm edits on independent or otherwise valid evidence; retain genuine particulars and remove unsupported distinctions.
5. Store broader statistical evidence separately from the executable graph, including dormant hypotheses and the conditioning context of rejected edits. Query it through low-dimensional bottlenecks; avoid repeating the same noise-driven changes.
6. Repeat: correct abstractions can enable discovery of previously inaccessible features.

Post-hoc model extraction reveals what is already encoded; residual discovery can recover what the graph missed if sufficient evidence remains.

## Two mathematical strands

- [Statistical identifiability and discovery power](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/STATISTICAL_IDENTIFIABILITY.md): what can be inferred from available evidence.
- [Optimisation tractability](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/OPTIMISATION_TRACTABILITY.md): what a learning trajectory can reach, even when the correct computation is supported.

The same observations and prior constraints imply the same information limits. Partial learning can improve subsequent evidence; coordinated rewrites can avoid local barriers. Neither guarantees universal superiority.

## Evidence and priorities

[Signal masking](https://github.com/jutaipal/self-abstracting-networks/tree/formal-fog-theory/theory/experiments/masked_interactions): interleaved fitting and residual discovery beats tested broad one-pass and restarted holistic methods under strong masking, but not consistently under weak masking. [Anchor-preserving paths](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/ANCHOR_PATHS.md): exact expansion paths for restricted factorised models. [Revisable guardrails](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/REVERSIBLE_GUARDRAILS.md) and [recursive counterexamples](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/RECURSIVE_ICK.md): conditional revision recovers genuine corrections and avoids permanent rejection; conservative editing can lose rare effects.

Next: learn unknown overlapping motifs and interactions, revise their boundaries, and test IID sequence-to-expression prediction against strong joint and constructive controls. Use supplied TF availability vectors, independent evidence, matched capacity and compute where possible. Prediction is primary; compression alone is not success.

## Start here

| Resource | Contents |
|---|---|
| [Theory and Lean](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/README.md) | Proofs, derivations and recent benchmarks |
| [Learning spectrum](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/LEARNING_SPECTRUM.md) | Features-first, holistic and post-hoc comparisons |
| [Integration](https://github.com/jutaipal/self-abstracting-networks/tree/research-integration) · [benchmark catalogue](https://github.com/jutaipal/self-abstracting-networks/blob/research-integration/benchmarks/README.md) | Organised workstreams and source provenance |
| [Features-first](https://github.com/jutaipal/self-abstracting-networks/tree/feature-abstraction-benchmark) | Rare-feature discovery, memory, attention |
| [Graph learning](https://github.com/jutaipal/self-abstracting-networks/tree/grokking-testbed) · [rewrite experiments](https://github.com/jutaipal/self-abstracting-networks/tree/self-abstraction-rewrite) | Structural learning and biological pilots |
| [Recursive discovery](https://github.com/jutaipal/self-abstracting-networks/tree/recursive-discovery-pilot) · [motif shoulders](https://github.com/jutaipal/self-abstracting-networks/tree/motifscan-shoulder-pilot) | Recursive and overlapping-feature tests |
| [Eight-slide review](https://github.com/jutaipal/self-abstracting-networks/tree/research-integration/docs/ai_ml_review) | Research overview |

Exploratory research; positive and negative results retained. No general advantage over strong joint optimisation or existing constructive methods is established. Private; institutional IP and licence review pending.

[Previous detailed README](README_DETAILED.md) retains branch-specific reproduction instructions, history and limitations. Run individual experiments in separate checkouts; scripts may overwrite outputs.
