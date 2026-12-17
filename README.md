# Self-abstracting networks and features-first learning

**Why:** improve independent prediction by recovering genuine low-dimensional computational rules, including rare particular mechanisms, instead of encoding high-dimensional sampling noise. Power-law feature importance is a central benchmark condition. Compression and search speed are secondary.

**What:** self-abstraction changes the computational graph through coordinated sharing, abstraction and particularisation; features-first discovers conditionally supported feature identities before jointly fitting their effects. Statistical memory and bottlenecked attention connect the two. Genuine systematic effects and supported exceptions must remain learnable. Correct abstraction can increase statistical power for further discovery.

**How:** compare against strong holistic, noise-adapted, constructive and multitask controls on identical IID data; test recursive discovery, reversible representation changes and independent evidence. The integrated architecture is still a hypothesis; present benchmarks do not establish general superiority or patentability.

## Central hypothesis: a spectrum of learning schedules

Features-first and holistic climbing are the two extremes, not mutually exclusive projects. At one extreme discover a bank of computational identities before joint quantitative fitting; at the other jointly optimize the representation and weights in a fixed graph. **Self-abstraction is the middle ground:** alternate ordinary fitting with evidence-based feature extraction, abstraction, particularisation and coordinated graph reconstruction. The operation may occur during training, or post hoc after conventional training, followed by further fitting. Its objective is better prediction through a smaller reusable representation of genuine signal, retaining supported private mechanisms rather than maximizing compression.

Post-hoc extraction from a trained function or its internal features is distinct from supervised residual discovery. The latter can find computations not encoded in the graph by revisiting observations or preserved statistical evidence. Do not equate absence in model outputs with absence in the data. A frozen representation may have irretrievably lost directions if no broader evidence remains.

Two mathematical strands must be kept separate: [statistical identifiability and discovery power](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/STATISTICAL_IDENTIFIABILITY.md) (what the evidence supports) and [optimisation tractability](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/OPTIMISATION_TRACTABILITY.md) (what a learning trajectory can reach). Same data and structural prior impose the same information limits on all methods. The key experimental test is whether intermediate fitting reveals supported computational identities that a one-pass feature-first bank misses, and whether coordinated rewrites reach better predictions than strong fixed-graph optimization. Recursive features-first and other constructive methods are mandatory controls: if they perform the same operations, the distinction is a schedule, not a new statistical principle.

See [learning spectrum theory](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/LEARNING_SPECTRUM.md) and [initial schedule comparison](https://github.com/jutaipal/self-abstracting-networks/tree/formal-fog-theory/theory/experiments/learning_spectrum). The initial results show mid-training and post-hoc residual repair can match features-first plus fitting, not that they outperform it. The research target is a regime where interleaving improves on both extremes under controlled data, complexity and compute. A new restricted [signal-masking benchmark](https://github.com/jutaipal/self-abstracting-networks/tree/formal-fog-theory/theory/experiments/masked_interactions) supplies such a case: partial fitting followed by residual discovery and joint fitting beats tested one-pass features-first and restarted fixed-graph optimization at the same final width, with fresh ablations; weaker masking is a negative control. [Variance derivation](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/SIGNAL_MASKING.md). This is not a resource-matched or universal separation.

## Organised workstreams

| Workstream | Start here | Original branch |
|---|---|---|
| Self-abstraction and structural learning | [workstreams/self_abstracting](workstreams/self_abstracting/README.md) | [grokking-testbed](https://github.com/jutaipal/self-abstracting-networks/tree/grokking-testbed) |
| Features-first and IID fog | [workstreams/features_first](workstreams/features_first/README.md) | [feature-abstraction-benchmark](https://github.com/jutaipal/self-abstracting-networks/tree/feature-abstraction-benchmark) |
| Statistical memory and attention | [workstreams/memory](workstreams/memory/README.md) | [feature-abstraction-benchmark](https://github.com/jutaipal/self-abstracting-networks/tree/feature-abstraction-benchmark) |
| Biological application | [workstreams/motifscan](workstreams/motifscan/README.md) | [motifscan-shoulder-pilot](https://github.com/jutaipal/self-abstracting-networks/tree/motifscan-shoulder-pilot) |

[Theory](docs/theory/README.md) · [Research synthesis and provenance](docs/research/README.md) · [Benchmark catalogue](benchmarks/README.md) · [Eight-slide AI/ML review](docs/ai_ml_review/README.md) · [Original archive](archive).

## Layout and reproduction

This integration branch groups actual source, analysis and result trees while preserving source-branch paths and history. Shared archive stored once. The motifscan workstream contains only its branch-specific additions. Original branches remain the reference for legacy run commands and external workflows; some scripts assume original root paths. `workstreams/memory` is an index to shared code, not a duplicate. The experiment catalogue is a first shared benchmark interface; no common executable learning package has been extracted yet.

Run `python tools/check_layout.py` to validate catalogue paths. For scientific reproduction, inspect each study's note and use a separate checkout (scripts may overwrite outputs). The original root [README](https://github.com/jutaipal/self-abstracting-networks/blob/main/README.md) describes branch history. [Provenance](docs/research/provenance.json) records exact source commits. The legacy SHA256SUMS is a historical snapshot, not an integration-wide checksum manifest.

Private research; license, ownership and IP review pending. No branch deletion or public release.
