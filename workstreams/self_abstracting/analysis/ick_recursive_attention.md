# Ick: negative evidence and recursive attention

## Motivation
Distinguish a datum that is unreliable from a datum that contradicts a particular general rule. The latter can be valuable evidence for a new abstraction, a veto, or a supported exception.

## Experiment
[Implementation](../experiments/ick_recursive_attention.js) and [648 raw rows](../results/ick_recursive_attention.tsv). Run from the repository root with Node.js:

    node experiments/ick_recursive_attention.js > results/ick_recursive_attention.tsv

Twelve seeds, three underlying rule families, three corruption conditions, six methods: 108 paired settings. Six binary context variables give 64 possible contexts, of which 16 are entirely withheld. There are 12 training and eight independently generated validation observations per seen context. Noise SD 0.3; corrupted observations (probability 0.18) have additional symmetric or positive offsets of magnitude 4.5. Four genuine exceptions in the exception benchmark are selected among the seen contexts.

Flat gates are literals, XOR, AND and local indicators. Composition adds intersections; veto adds intersections with complements. The grammar is supplied, not autonomously discovered. Orthogonal matching pursuit selects atoms from weighted context sufficient statistics, with a heuristic syntax-cost penalty. Independent noisy validation uses Huber loss to select the path and penalty. No held-out contexts enter model selection.

Two-fold within-context median residuals flag suspicious observations (3.5 robust SD). The ignore method assigns flagged samples zero weight. Reverse assigns weight -0.25, reversing the contribution to a squared-error gradient. If aggregated weights do not yield a bounded context-level quadratic objective, the fit falls back to ignoring flagged observations. This happened in 4/12 symmetric and 5/12 biased exception seeds. This is a fixed signed-weight experiment, not an end-to-end learned negative-attention network.

## Results: recursive rules plus genuine exceptions
Mean unseen-context RMSE:
| Method | Clean | Symmetric | Biased |
|---|---:|---:|---:|
| Flat ordinary | .617 | .682 | .932 |
| Compositional ordinary | .148 | .668 | 1.112 |
| Veto ordinary | .032 | .703 | 1.023 |
| Compositional ignore | .148 | .189 | .203 |
| Veto ignore | .032 | .189 | .297 |
| Veto reverse | .032 | .275 | .314 |

Mean RMSE on the four known exceptional contexts, symmetric/biased corruption: veto-ignore .105/.161, veto-reverse .301/.829. The flagging method can distinguish repeated within-context shifts from independent contamination; it cannot identify coherent context-wide corruption without additional evidence.

On clean recursive rules without local exceptions, ordinary compositional and veto fits both have unseen-context RMSE .027; veto uses 3.75 atoms on average versus 4.667. The identity A(1-B) = A-AB means that veto gates are not inherently more expressive than signed sums of intersections: the benefit is in structural search and coding.

## Interpretation and next tests
- Negative evidence should be indexed by both observation and candidate rule. Preserve a valid counterexample for learning a residual or alternative rule, rather than suppressing all its learning.
- Distinguish applicability inhibition from reversing a parameter gradient. Gradient reversal can amplify noise or introduce systematic bias; a signed quadratic can be unbounded.
- Test independently validated gradient alignment: for candidate gradient g and evidence gradient h, the first-order evidence loss change for a step -eta*w*g is -eta*w*(h dot g). A negative coefficient is locally beneficial when h dot g is negative, but this depends on independent, representative evidence and finite step control.
- Next compare rule-specific inhibition, abstention, and gradient reversal under independent evidence and rare-context controls, including structured/correlated corruption, and extend to learned continuous gates and ordinary neural networks. The current benchmark uses discrete contexts, repeated samples and a supplied grammar; it does not establish neural wake-sleep superiority or novel negative learning mathematics.

Related established work: [Differential Transformer](https://arxiv.org/abs/2410.05258), [Learning to Reweight Examples](https://proceedings.mlr.press/v80/ren18a.html), [Negative Learning for Noisy Labels](https://arxiv.org/abs/1908.07387), [Learning Extended Logic Programs](https://ijcai.org/proceedings/1997/27).
