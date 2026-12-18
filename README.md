Under construction, AI generated with concept-level guidance from J. Taipale

# Self-abstracting networks

## Objective

Develop learning systems that discover and quantitatively learn **many genuine mechanisms, including rare ones**, without fitting unnecessary sampling noise, and with fewer computations and training examples. Our main biological target is sequence-to-expression and tissue-specific gene regulation, but the problem is general. The goal is a compact predictive representation of general rules and statistically supported particulars.

## Theory

Our central hypothesis concerns **the learning path through representational space**, not a change in fundamental information-theoretic limits. In systems with a long-tailed distribution of mechanism importance, strong signals can mask weak ones, and joint optimisation can follow a trajectory that fits sampling noise while genuine mechanisms remain unlearned (the *fog of war*). A compact, generalisable representation may be statistically supported and representable within the model but difficult to reach through conventional local updates.

Self-abstraction interleaves quantitative fitting, discovery, and reversible reconstruction of the representation. It seeks to remove unnecessary degrees of freedom, preserve supported computations, and restore or introduce particular distinctions when evidence warrants them. Reducing residual nuisance variation and reusing learned rules can improve the statistical power of subsequent discovery along this path. Coordinated reconstruction can make different learning trajectories accessible. The objective is not merely faster convergence to a training-loss minimum, but a path towards a representation that generalises better.

The statistical question is what can be learned from the available evidence; the optimisation question is whether a specified learner can reach that representation within its budget. Abstraction cannot create information that is absent from the data or evade the information-theoretic bound for the same statistical model. Sparse estimation complexity explains why compact representations can be desirable, but does not by itself prove a path advantage. Incorrect generalisation must remain reversible.

## Falsifiable hypotheses

Compare learning paths with matched data, available prior information, and, wherever possible, predictive hypothesis class and computation budget. The four primary outcomes are:

- **Mechanism recovery:** functional recovery of genuine mechanisms and interactions, especially the rare ones, using independent perturbation tests.
- **Noise rejection:** reduced memorisation of sampling noise and unsupported effects, at comparable genuine mechanism recovery.
- **Computational efficiency:** actual discovery, training and inference cost (time, arithmetic, memory), at comparable prediction and mechanism recovery.
- **Sample efficiency:** fewer training or new-task examples to reach prespecified prediction and mechanism-recovery targets, including unseen combinations.

Measure held-out prediction alongside these outcomes. Distinguish statistical impossibility from failure of a learning path by using known-truth generators, oracle controls, noise replicates, and extended and compute-matched training. Ablate discovery, abstraction and revision separately; compare the same CNN architecture under different initialisations or learning procedures, and include strong conventional sparse, joint, transfer and compression methods. Human abstraction is motivation, not proof of these advantages. [Mathematical conditions and evaluation protocol](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/EFFICIENCY_TRANSFER.md).

## Experimental support

On controlled benchmarks with known ground truth, the tested approaches:

- **Recover ten times as many functional mechanisms as a conventional convolution/attention network**, including all rarest-quartile mechanisms versus none in two matched sequence datasets; excess prediction error is approximately 58-fold lower.
- **Reduce prediction error by 97% compared with one-pass motif discovery** through recursive discovery and adaptive representation size, approaching the oracle that knows the true motif identities.
- **Reduce prediction error by 38% and nearly double rare-mechanism predictive skill** through selective motif abstraction at the same feature-channel budget on degenerate, context-dependent sequence benchmarks.
- **Reduce prediction error by 56% compared with broad features-first discovery plus joint fitting, and by 76% compared with restarted holistic optimisation**, under strong signal masking at equal final width.
- **Enable discovery of previously masked interactions** by revising existing abstractions; in a restricted quantitative sequence-expression benchmark, this reduces error by 35% relative to the tested continuous feature representation.
- **Recover additional rare matrix interactions and reduce representation size** through conditional discovery and revisitation of interaction partners.

- **Reduce target samples fourfold** on a controlled shared linear task (32 vs 128 examples for a predeclared error target), compared with target-only ridge; the rank-matched unmodified anchor bank never reaches it on the tested grid. Ordinary PCA transfer is identical to reconstruction here, and large private effects reverse the advantage.
- **Reduce executed arithmetic 7.1-fold and measured CPU latency 5.7-fold** for a selected larger exact rank-16 multi-output computation, with unchanged predictions. Small workloads can be slower; this is ordinary factored execution, not yet a neural architecture result.

[Transfer ablation and execution measurements](https://github.com/jutaipal/self-abstracting-networks/tree/formal-fog-theory/theory/experiments/efficiency_transfer)

These results support the proposed learning principles in specific synthetic settings. They do not yet establish the superiority of a complete self-abstracting network on real gene expression, or an inherent inability of all CNNs to learn rare mechanisms. Classical residual fitting, pooling and shrinkage explain part of the observed gains; total computational and description costs are not matched.

[Detailed experimental results](#detailed-experimental-results) · [Mechanism-resolved benchmarks](https://github.com/jutaipal/self-abstracting-networks/tree/mechanism-resolved-benchmarks/benchmarks) · [Mathematical theory and proofs](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/README.md)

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

## Detailed experimental results

### Conventional neural training misses rare mechanisms in the tested benchmark

On MR001, the learner sees noisy quantitative expression from random 80-bp sequences containing 40 genuine motifs and 8 null controls at long-tailed frequencies. Held-out matched sequence interventions test whether it predicts the effect of each individual motif.

| Method (same two MR001 datasets) | Functionally recovered / 40 (mean) | Rarest 10 active mechanisms recovered (two seeds) | IID excess MSE |
|---|---:|---:|---:|
| Miniature reverse-complement convolution/attention network | **4** | **0/10, 0/10** | 6.843 |
| Network + recursive residual discovery | 37 | 9/10, 8/10 | 2.933 |
| Recursive exact-motif discovery + joint regression | **40** | **10/10, 10/10** | 0.118 |
| Oracle (true motif identities) | 40 | — | 0.0366 |

Functional recovery requires the mean signed intervention effect to be between 50% and 150% of the true effect. The network recovered only 5/40 and 3/40 mechanisms; the recursive learner recovered 40/40 on both datasets. The network's mean rarest-quartile effect ratio was 0.066 versus 0.926 for recursive discovery. Training the first network to 36 rather than 12 epochs did not improve its validation-selected checkpoint.

A separate conventional CNN pilot on the first dataset likewise predicted only **2.1% of the true signed effect magnitude on average in the rarest rank quartile** (2.8% after ordinary continuation); motifscan exact-seed discovery plus joint ridge recovered 46.8%. These are functional prediction failures, not direct proof that no internal detector exists.

[Conventional CNN results](https://github.com/jutaipal/self-abstracting-networks/blob/mechanism-resolved-benchmarks/benchmarks/mechanism_resolved/RESULTS_MR001.md) · [Convolution/attention comparison and extended training](https://github.com/jutaipal/self-abstracting-networks/tree/mechanism-resolved-benchmarks/benchmarks/mechanism_resolved/mini_ag).

The exact-word generator favours the exact-motif representation. These are small synthetic experiments with specific architectures, training schedules and two independent datasets, not a claim that CNNs inherently cannot learn rare motifs or an evaluation of pretrained AlphaGenome.

| Experiment | Demonstrated result |
|---|---|
| [Rare motif discovery (MR002)](https://github.com/jutaipal/self-abstracting-networks/blob/mechanism-resolved-benchmarks/benchmarks/mechanism_resolved/RESULTS_MR002_REVISION.md) | **All 40 active motifs recovered on all six seeds.** Recursive discovery with validation-selected bank size reduces excess MSE from 1.379 (one-pass, 64 features) to 0.0437; oracle 0.0383. |
| [Selective motif abstraction (MR004)](https://github.com/jutaipal/self-abstracting-networks/tree/mechanism-resolved-benchmarks/benchmarks/mechanism_resolved/revisable_pooling) | **37.7% lower IID excess MSE** and **1.97× rarest-quartile intervention skill** versus recursive exact discovery at 96 feature channels, improving all four frequency bins on each of three seeds. Broad mismatch pooling worsens prediction. |
| [Interleaved learning under signal masking](https://github.com/jutaipal/self-abstracting-networks/tree/formal-fog-theory/theory/experiments/masked_interactions) | **56% lower population excess MSE** than broad one-pass discovery plus joint fitting (0.186 vs 0.423); wins on 7/8 seeds at the same final width under strong masking. Beats the tested three-restart holistic control on 8/8 seeds. |
| [Revisable and overlapping rules](https://github.com/jutaipal/self-abstracting-networks/tree/recursive-discovery-pilot/theory/experiments/abstraction_enables_discovery) | In a three-stage interaction experiment, the original abstraction detects the deliberately masked third-order effect on 0/40 seeds; the revised abstraction on 39/40. Continuous low-rank estimation also detects it, but the revised representation has lower prediction error. |
| [Quantitative sequence expression](https://github.com/jutaipal/self-abstracting-networks/tree/recursive-discovery-pilot/theory/experiments/raw_expression_recursive) | From combined noisy expression measurements, revised groups reduce excess MSE by 35% versus the tested continuous representation and beat variant-level shrinkage on 8/8 fresh seeds in the aligned condition. Known sequence sites and interaction language. |
| [Sparse matrix interactions](https://github.com/jutaipal/self-abstracting-networks/blob/mechanism-resolved-benchmarks/benchmarks/matrix_interactions/JOINT_REVISIT.md) | All 40 main effects and three interactions recovered on 8/8 enriched seeds. Joint revisitation uses 9% fewer main channels than bulk conditional expansion at similar error; under natural sampling, low-support revisitation recovers the intermediate interaction on 8/8 rather than 5/8 seeds. |

**What has not worked:** naive motif pooling; some neural graph-rewrite and post-hoc attribution reinforcement pilots; conservative individual boundary edits with little evidence; local edits that lose to conventional tree reconstruction. Under weak masking, joint/one-pass controls can win. The rarest independent matrix interaction remains undetectable when joint observations are absent or extremely sparse. MR004 pair discovery remains weak.

**Scope:** these are benchmark-specific comparisons, not universal superiority or demonstrated improvement on real tissue-specific expression prediction. Equal feature-channel count or final width does not imply equal total description length or compute. The current positive results also admit classical statistical explanations (conditional residual fitting, pooling and shrinkage).

## Mathematical evidence and priorities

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
| [Mechanism-resolved sequence benchmarks](https://github.com/jutaipal/self-abstracting-networks/tree/mechanism-resolved-benchmarks/benchmarks/mechanism_resolved) · [matrix benchmarks](https://github.com/jutaipal/self-abstracting-networks/tree/mechanism-resolved-benchmarks/benchmarks/matrix_interactions) | Per-mechanism intervention metrics and rare-effect recovery |
| [Recursive discovery](https://github.com/jutaipal/self-abstracting-networks/tree/recursive-discovery-pilot) · [motif shoulders](https://github.com/jutaipal/self-abstracting-networks/tree/motifscan-shoulder-pilot) | Recursive and overlapping-feature tests |
| [Eight-slide review](https://github.com/jutaipal/self-abstracting-networks/tree/research-integration/docs/ai_ml_review) | Research overview |

Exploratory research; positive and negative results retained. No general advantage over strong joint optimisation or existing constructive methods is established. Private; institutional IP and licence review pending.

[Previous detailed README](README_DETAILED.md) retains branch-specific reproduction instructions, history and limitations. Run individual experiments in separate checkouts; scripts may overwrite outputs.
