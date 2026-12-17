# Self-abstracting networks and features-first learning

Private exploratory research project. The principal aim is **better out-of-sample prediction through discovery of low-dimensional computational rules, while retaining genuine particular mechanisms and suppressing unsupported high-dimensional sampling noise**. Compression, interpretability and search efficiency are useful consequences or tools, not substitutes for predictive performance.

## Central hypothesis: a spectrum of learning schedules

Features-first and holistic climbing are the two extremes, not mutually exclusive projects. At one extreme discover a bank of computational identities before joint quantitative fitting; at the other jointly optimize the representation and weights in a fixed graph. **Self-abstraction is the middle ground:** alternate ordinary fitting with evidence-based feature extraction, abstraction, particularisation and coordinated graph reconstruction. The operation may occur during training, or post hoc after conventional training, followed by further fitting. Its objective is better prediction through a smaller reusable representation of genuine signal, retaining supported private mechanisms rather than maximizing compression.

Post-hoc extraction from a trained function or its internal features is distinct from supervised residual discovery. The latter can find computations not encoded in the graph by revisiting observations or preserved statistical evidence. Do not equate absence in model outputs with absence in the data. A frozen representation may have irretrievably lost directions if no broader evidence remains.

Two mathematical strands must be kept separate: [statistical identifiability and discovery power](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/STATISTICAL_IDENTIFIABILITY.md) (what the evidence supports) and [optimisation tractability](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/OPTIMISATION_TRACTABILITY.md) (what a learning trajectory can reach). Same data and structural prior impose the same information limits on all methods. The key experimental test is whether intermediate fitting reveals supported computational identities that a one-pass feature-first bank misses, and whether coordinated rewrites reach better predictions than strong fixed-graph optimization. Recursive features-first and other constructive methods are mandatory controls: if they perform the same operations, the distinction is a schedule, not a new statistical principle.

See [learning spectrum theory](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/LEARNING_SPECTRUM.md) and [initial schedule comparison](https://github.com/jutaipal/self-abstracting-networks/tree/formal-fog-theory/theory/experiments/learning_spectrum). The initial results show mid-training and post-hoc residual repair can match features-first plus fitting, not that they outperform it. The research target is a regime where interleaving improves on both extremes under controlled data, complexity and compute. A new restricted [signal-masking benchmark](https://github.com/jutaipal/self-abstracting-networks/tree/formal-fog-theory/theory/experiments/masked_interactions) supplies such a case: partial fitting followed by residual discovery and joint fitting beats tested one-pass features-first and restarted fixed-graph optimization at the same final width, with fresh ablations; weaker masking is a negative control. [Variance derivation](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/SIGNAL_MASKING.md). This is not a resource-matched or universal separation.

## Two complementary research aims

### 1. Self-abstracting networks (representation-first structural learning)

A network should be able to change the computational representation through which it learns, rather than only adjust weights in a fixed graph. During wake it learns from observations; during sleep it proposes coordinated changes to the graph: sharing reusable primitives, removing unsupported distinctions, expanding or particularising a general rule when residual evidence warrants it, and transferring weights across function-preserving rewrites where possible. Multiple overlapping rules and supported private exceptions must coexist.

The hypothesis is that correct abstraction reduces effective search dimensionality and estimation noise, increasing statistical power for subsequent discovery. Coordinated moves through partially ordered representation spaces (Hasse-like abstraction/particularisation) may also escape poor solutions that incremental weight updates or isolated edits cannot reach. Neither a general escape guarantee nor global optimality has been established.

### 2. Features-first learning (evidence-first discovery)

Discover computational features using their own conditional statistical support, rather than ranking all candidate features solely by immediate global training-loss reduction. Then jointly fit and refine the supported features and their interactions to predict the observations. In long-tailed systems, many genuine but globally weak mechanisms compete with high-dimensional sampling noise (the **fog of war**). The working hypothesis is that low-dimensional genuine signal remains detectable locally even when its global contribution is small. Power-law feature importance is a central benchmark condition, alongside uniform controls; it is not assumed mathematically necessary.

Features-first is both an independent learning approach and a strong baseline for self-abstraction. The integrated architecture must ultimately demonstrate what repeated abstraction adds beyond a single feature-discovery and joint-fitting pass. Retain genuine rare mechanisms and systematic effects where supported, not just the largest effects or a single general rule. Distinguish evidence of equivalence from absence of evidence of difference.

### Connecting the aims: statistical memory and attention

Separate the evidence retained by the learner from the active executable graph. Preserve conditional statistics, uncertainty, provenance and dormant hypotheses where feasible; use memory to propose new computations and reconstruct the graph without raw-data replay when the statistics suffice. Remember failed abstractions to avoid unproductive oscillation, but allow new evidence to overturn them.

Attention to memory must be bottlenecked through low-dimensional reusable queries **and** returned computations, including routing and decoder complexity. A narrow embedding alone does not prevent memorisation. Provisional evidence may guide search; independent confirmation or valid adaptive inference is required for structural acceptance. Repeated queries must not count the same noise as independent evidence. Supported particular directions need an exception path.

The proposed cycle is **discovery → abstraction → increased statistical power → further discovery → particularisation/reconstruction as needed**. This is a research hypothesis, not an established general-purpose architecture.

## Start here: organised research and eight-slide review

The [research-integration branch](https://github.com/jutaipal/self-abstracting-networks/tree/research-integration) is the new organised working snapshot: source, analysis and results grouped by workstream, with a shared benchmark catalogue and exact source-commit provenance. Start with its [README](https://github.com/jutaipal/self-abstracting-networks/blob/research-integration/README.md), [benchmark catalogue](https://github.com/jutaipal/self-abstracting-networks/blob/research-integration/benchmarks/README.md) and [short why → what → how presentation](https://github.com/jutaipal/self-abstracting-networks/blob/research-integration/docs/ai_ml_review/feature_first_ai_ml_review.pptx). Original branches retain their paths and history; the integration branch is a staged consolidation, not a new unified training API.

## Main research directions and where to start

| Direction | Entry point |
|---|---|
| Theory, Hasse-space rewrites, wake–sleep and fog | [Theory](https://github.com/jutaipal/self-abstracting-networks/blob/feature-abstraction-benchmark/THEORY.md), [Self-abstraction and fog](https://github.com/jutaipal/self-abstracting-networks/blob/feature-abstraction-benchmark/SELF_ABSTRACTION_FOG.md), [Grokking progress](https://github.com/jutaipal/self-abstracting-networks/blob/grokking-testbed/RESEARCH_PROGRESS.md) |
| Features-first, rare mechanisms and IID fog | [Feature discovery summary](https://github.com/jutaipal/self-abstracting-networks/blob/feature-abstraction-benchmark/FEATURE_DISCOVERY_SUMMARY.md), [IID benchmark](https://github.com/jutaipal/self-abstracting-networks/blob/feature-abstraction-benchmark/experiments/FOG_IID.md), [Nonlinear power-law benchmark](https://github.com/jutaipal/self-abstracting-networks/blob/feature-abstraction-benchmark/experiments/POWERLAW_NONLINEAR.md) |
| Memory, graph reconstruction and recursive discovery | [Memory fog](https://github.com/jutaipal/self-abstracting-networks/blob/feature-abstraction-benchmark/experiments/MEMORY_FOG.md), [Shared graph reconstruction](https://github.com/jutaipal/self-abstracting-networks/blob/feature-abstraction-benchmark/experiments/SHARED_GRAPH_RECONSTRUCTION.md), [Abstraction and statistical power](https://github.com/jutaipal/self-abstracting-networks/blob/feature-abstraction-benchmark/experiments/ABSTRACTION_POWER.md), [Recursive abstraction](https://github.com/jutaipal/self-abstracting-networks/blob/feature-abstraction-benchmark/experiments/recursive_abstraction/README.md) |
| Bottlenecked attention and adaptive rank | [Design constraint](https://github.com/jutaipal/self-abstracting-networks/blob/feature-abstraction-benchmark/experiments/innovation_attention/BOTTLENECK.md), [Attention benchmark](https://github.com/jutaipal/self-abstracting-networks/blob/feature-abstraction-benchmark/experiments/bottleneck_attention/README.md), [Adaptive rank](https://github.com/jutaipal/self-abstracting-networks/blob/feature-abstraction-benchmark/experiments/bottleneck_attention/ADAPTIVE_RANK.md) |
| Biological applications: motifs, shoulders, grammar and context-gated predictions | [Feature discovery summary](https://github.com/jutaipal/self-abstracting-networks/blob/feature-abstraction-benchmark/FEATURE_DISCOVERY_SUMMARY.md), [Crossed reporter experiments](https://github.com/jutaipal/self-abstracting-networks/tree/feature-abstraction-benchmark/experiments/crossed_reporter), [Motifscan shoulder pilot](https://github.com/jutaipal/self-abstracting-networks/blob/motifscan-shoulder-pilot/experiments/motifscan_shoulder/README.md) |

For a concise review, start with [RESEARCH_SYNTHESIS.md](https://github.com/jutaipal/self-abstracting-networks/blob/feature-abstraction-benchmark/RESEARCH_SYNTHESIS.md) and the [AI/ML review materials](https://github.com/jutaipal/self-abstracting-networks/tree/feature-abstraction-benchmark/docs/ai_ml_review). For complementary graph-rewrite, grokking and real-data results (including negative findings), see [RESEARCH_PROGRESS.md](https://github.com/jutaipal/self-abstracting-networks/blob/grokking-testbed/RESEARCH_PROGRESS.md).

## Git branches

These are actual development branches, not independent definitions of the research aims.

| Branch | Role |
|---|---|
| [main](https://github.com/jutaipal/self-abstracting-networks/tree/main) | Default landing page; historical wake–sleep snapshot and archive. |
| [research-integration](https://github.com/jutaipal/self-abstracting-networks/tree/research-integration) | Organised cross-branch research snapshot: workstreams, theory, benchmark catalogue, concise deck and provenance. New integration work should start here. |
| [feature-abstraction-benchmark](https://github.com/jutaipal/self-abstracting-networks/tree/feature-abstraction-benchmark) | Features-first discovery, IID fog, gated linear/nonlinear long-tail benchmarks, memory, recursive abstraction and bottlenecked attention. Active research; [draft PR #1](https://github.com/jutaipal/self-abstracting-networks/pull/1) targets main. |
| [formal-fog-theory](https://github.com/jutaipal/self-abstracting-networks/tree/formal-fog-theory) | Statistical and optimisation theory, Lean proofs, anchored graph paths and learning-schedule benchmarks. |
| [grokking-testbed](https://github.com/jutaipal/self-abstracting-networks/tree/grokking-testbed) | Complementary structural-learning experiments: graph rewrites, grokking, contradiction subspaces, evidence ledgers, shard discovery and real-network/sequence pilots. |
| [motifscan-shoulder-pilot](https://github.com/jutaipal/self-abstracting-networks/tree/motifscan-shoulder-pilot) | Specialised application pilot for detecting overlapping/shoulder motif features, with dedicated code, tests and workflow. Also contains inherited structural-learning history. |

Original branches remain available. The integration branch consolidates their relevant source trees without deleting or merging the original branches.

## Evidence and limitations

- Matched-candidate synthetic IID experiments show that conditional evidence can recover rare mechanisms missed by global forward loss selection. Nonlinear power-law experiments extend this beyond a fixed linear dictionary.
- Exact polynomial sufficient statistics can reproduce features-first learning and permit graph reconstruction after discarding observations. This does not imply scalable memory for arbitrary deep networks, or superiority over unrestricted features-first.
- Correct shared abstractions increase discovery power; incorrect abstractions can erase genuine particulars. Recursive and strict bottlenecked memory queries are promising, but ordinary multitask factorisation, sparse learning and noise-aware holistic training are often competitive or better. Automatic rank selection remains imperfect under very steep tails.
- Grokking and structural-rewrite results are encouraging in some specialised tasks; real-data and matched-architecture controls do not establish consistent predictive superiority. Preserve these negative results.
- Distinguish raw IID test MSE from excess population risk and feature recovery. Compare on identical data, supplied gates, capacity and compute where possible. For TF-gated biological experiments the expression/availability vector is supplied, not inferred; multiple gates may be active.
- Existing literature includes constructive networks, gradient starvation, MDL, DreamCoder, multitask learning, dynamic sparsity, compressive learning and memory-augmented models. The components are not individually claimed as inventions; the integrated hypothesis needs stronger evidence and prior-art review.

## Repository organisation

The first reorganisation is implemented on [research-integration](https://github.com/jutaipal/self-abstracting-networks/tree/research-integration):

```text
README.md
workstreams/
  self_abstracting/  # original structural-learning source, analysis, results
  features_first/   # IID fog, nonlinear discovery, source and results
  memory/           # cross-cutting memory and attention index
  motifscan/        # application-specific implementation, analysis, results
docs/
  theory/           # derivations and hypotheses
  research/         # synthesis and source-commit provenance
  ai_ml_review/     # concise editable deck and generator
benchmarks/         # shared machine-readable study catalogue
tools/              # layout validation
archive/            # historical files, preserved unchanged
```

The source workstreams are preserved as Git objects, rather than individually rewritten or refactored. The benchmark catalogue distinguishes studies with committed code from notes/summary-only studies. Legacy scripts and workflows may still require their original branch checkout. The historical SHA256SUMS is not an integration-wide manifest. The next migration stage is a shared executable benchmark interface and tested reusable `src/` modules for features-first discovery, graph rewriting and evidence memory; these are not yet implemented. No code merge into main or visibility change.

## Reproduction

Historical wake–sleep shared-head experiment (available on main):
```sh
python -m pip install numpy scikit-learn
OPENBLAS_NUM_THREADS=1 python experiments/wake_sleep_shared_head.py
```

Recent feature/memory experiments (checkout `feature-abstraction-benchmark`):
```sh
python -m pip install numpy scipy pandas
cd experiments/bottleneck_attention
python reproduce.py
python rank_search.py
```

See individual benchmark notes for required dependencies, seed schedules and interpretation. Scripts can overwrite results; run in a separate checkout or preserve existing outputs first. The historical archive contains exploratory code with differing dependencies, hardcoded paths and incomplete runs; not every historical experiment has been independently rerun or audited. Some research notes describe separately retained executable archives rather than complete in-repo reproduction packages. Requirements are not a locked environment. Lean prototypes require a separate Lean environment.

## Priority

The decisive next step is an integrated benchmark with unknown compositional linear/nonlinear primitives, long-tailed importance and supported exceptions: compare noise-aware holistic learning, features-first, and repeated memory-driven graph abstraction at matched data/compute budgets. Test whether abstraction enables *new* discoveries and improved IID prediction beyond strong alternatives, then validate on genuinely independent measured biological data. Develop scalable memory and calibrated evidence accounting in parallel.

Private research; license and institutional IP strategy remain undecided. Review provenance, permissions, novelty and reproducibility before any public release.
