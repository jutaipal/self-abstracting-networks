# Self-abstracting networks

Coordinated graph rewrites, Hasse-space moves, learning shared primitives and supported residuals, grokking and real-network tests. Start with [research progress](RESEARCH_PROGRESS.md), including negative results, then [analysis](analysis) and [experiments](experiments).

Source snapshot: [grokking-testbed at 28d33d9](https://github.com/jutaipal/self-abstracting-networks/tree/28d33d92e277894baa358008507a2d432f727fca). Experiment and result trees retain their original files, including inherited experiments and cross-cutting shard/feature studies. Some scripts expect external data or original checkout paths; follow the original branch instructions. No new runs performed by this reorganisation.

## Main-track experiments: actual learned graph abstraction

- [First rewrite and future learning](experiments/graph_rewrite_transfer/README.md): actual nonlinear graph replacement; fresh extraction-only and direct constructive controls match its later-learning performance.
- [Recursive graph rewrites](experiments/recursive_graph/README.md): two learned computational levels, compression and transfer, but unmerged units predict the next tasks better. Preserve evidence and selectively reopen supported particulars; do not equate old-task compression with improved learning capacity.
