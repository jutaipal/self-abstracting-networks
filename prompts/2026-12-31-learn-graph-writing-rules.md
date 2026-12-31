# Learn the graph-writing rules themselves

2026-12-31 · Antigravity (Gemini, High reasoning)

Follow-up to [generative-graph-writer](2026-12-31-generative-graph-writer.md).

## User message (verbatim)

```
**Mission — Learn the graph-writing rules themselves**

Start from `jutaipal/self-abstracting-networks`, branch `generative-graph-writer`, commit `3b4c226`. Read `benchmarks/generative_graph_writer/` and the graph-walk work on `san-primitives-lens-compose`.

Develop SAN's ability to learn how to construct a computational graph appropriate to a particular problem, leaving suitable parameters trainable on a leash.

The central hypothesis is that successful graph-writing procedures are themselves compressible and can be discovered by self-abstraction across problems.

Use existing SAN capabilities where useful, including Layer Cake, Red Plenty, Neural Pioneer, adversarial residual analysis, reversible abstraction and active learning. You have freedom to choose the architecture.

The Go experiment provides an initial discriminating test. Can SAN discover iteration from elementary operations, recognise repeated computational subgraphs, compress them into reusable recursive rules and determine when recursion is appropriate? Withhold the finished graph-walk solution from the discovery arm.

Preserve competing explanations when observations cannot distinguish them. Allow SAN to request or generate informative observations that resolve the ambiguity.

Distinguish three levels of achievement:

1. Selecting supplied graph primitives.
2. Discovering new compositions and reusable computational subgraphs.
3. Learning transferable rules for writing graphs on unfamiliar problems.

Aim for level 3. Test transfer across graph sizes, topologies and problem families, including cases where recursion is wrong. Compare against strong analytical and conventional baselines at matched budgets. Retain negative results.

Keep the approach domain-independent, computationally economical and compatible with future increases in model capability and compute. Mathematical formalisation is welcome where it clarifies substantive questions.

Prioritise rapid exploration and active falsification. Do not require statistical significance to explore promising directions. Where uncertain, explore several distinct hypotheses.

Work on a new research branch. Preserve existing functionality, prompts, seeds, code and results. Follow AGENTS.md. Report what was supplied, what was genuinely learned, what transferred and what remains unresolved. Leave novelty and breakthrough assessments to independent evaluation.
```

## Research branch

`learn-graph-writing-rules` descends from `generative-graph-writer` at `3b4c2262018437f2a6aa8430db65b3af9d6732f2`. The Go 5A benchmark loader reads `san-primitives-lens-compose` at `019edf7c3ec66e305dc2c0943a692dccd1de7d5e` strictly for the exact pinned board/label split (withholding `graph_primitives.py` from all discovery arms).

- `b0000d56`: Add domain-independent graph IR, DAG recursion compressor, Layer Cake/Red Plenty meta-policy, Neural Pioneer, active query synthesizer, and 7 invariant tests.
- `91c6214c`: Add Go 5A discriminating pilot, 9-source/14-transfer multi-family benchmark, and raw results across `ultra_b1`, `tight_b6`, and `std_b12` budgets.
- `9cdeaa3f`: Add technical reports, `OPEN_WALLS.md` handoff, 300-DPI Nature-style figures, and visually verified 4-page PDF brief.
