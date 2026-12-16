# Self-abstracting networks and features-first learning

Private exploratory research project. The principal aim is **better out-of-sample prediction through discovery of low-dimensional computational rules, while retaining genuine particular mechanisms and suppressing unsupported high-dimensional sampling noise**. Compression, interpretability and search efficiency are useful consequences or tools, not substitutes for predictive performance.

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
| [main](https://github.com/jutaipal/self-abstracting-networks/tree/main) | Default branch; historical wake–sleep snapshot and archive, plus this project overview. Not yet the integrated current implementation. |
| [feature-abstraction-benchmark](https://github.com/jutaipal/self-abstracting-networks/tree/feature-abstraction-benchmark) | Features-first discovery, IID fog, gated linear/nonlinear long-tail benchmarks, memory, recursive abstraction and bottlenecked attention. Active research; [draft PR #1](https://github.com/jutaipal/self-abstracting-networks/pull/1) targets main. |
| [grokking-testbed](https://github.com/jutaipal/self-abstracting-networks/tree/grokking-testbed) | Complementary structural-learning experiments: graph rewrites, grokking, contradiction subspaces, evidence ledgers, shard discovery and real-network/sequence pilots. |
| [motifscan-shoulder-pilot](https://github.com/jutaipal/self-abstracting-networks/tree/motifscan-shoulder-pilot) | Specialised application pilot for detecting overlapping/shoulder motif features, with dedicated code, tests and workflow. Also contains inherited structural-learning history. |

No merge, rename or deletion of these branches is implied by this overview.

## Evidence and limitations

- Matched-candidate synthetic IID experiments show that conditional evidence can recover rare mechanisms missed by global forward loss selection. Nonlinear power-law experiments extend this beyond a fixed linear dictionary.
- Exact polynomial sufficient statistics can reproduce features-first learning and permit graph reconstruction after discarding observations. This does not imply scalable memory for arbitrary deep networks, or superiority over unrestricted features-first.
- Correct shared abstractions increase discovery power; incorrect abstractions can erase genuine particulars. Recursive and strict bottlenecked memory queries are promising, but ordinary multitask factorisation, sparse learning and noise-aware holistic training are often competitive or better. Automatic rank selection remains imperfect under very steep tails.
- Grokking and structural-rewrite results are encouraging in some specialised tasks; real-data and matched-architecture controls do not establish consistent predictive superiority. Preserve these negative results.
- Distinguish raw IID test MSE from excess population risk and feature recovery. Compare on identical data, supplied gates, capacity and compute where possible. For TF-gated biological experiments the expression/availability vector is supplied, not inferred; multiple gates may be active.
- Existing literature includes constructive networks, gradient starvation, MDL, DreamCoder, multitask learning, dynamic sparsity, compressive learning and memory-augmented models. The components are not individually claimed as inventions; the integrated hypothesis needs stronger evidence and prior-art review.

## Repository organisation

Current structure: `archive/` preserves historical Python/Lean experiments and results with original names; `experiments/` contains active scripts and experiment notes; `results/` holds selected summaries and some raw results; `docs/` and `analysis/` hold research/review material on the branches that contain them. `SHA256SUMS` preserves snapshot checksums, not a manifest of all subsequent work.

Proposed gradual reorganisation (not implemented yet):

```text
README.md
docs/
  theory/           # hypotheses, derivations, related work
  research/         # synthesis, roadmap, experiment index
src/
  self_abstracting/ # graph, abstraction and particularisation
  features_first/   # proposals, evidence, joint fitting
  memory/          # statistical memory and bottlenecked access
benchmarks/
  synthetic/       # IID fog, power laws, linear/nonlinear, nulls
  real_data/        # sequence prediction and other measured data
  baselines/        # matched holistic and constructive controls
experiments/       # versioned exploratory studies and run configs
results/           # summaries, run manifests and provenance
tests/             # exact rewrites, memory equality, statistics
archive/           # historical snapshot, unchanged
```

Use a shared benchmark interface and split/seed protocol, keep each experiment's source/config/results traceable, and extract reusable implementation only after repeated use. Avoid moving historical files until their imports, documentation, workflows, reproduction commands and checksums have been checked. Research directions should eventually live as modules in one integrated repository rather than permanent divergent Git branches.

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
