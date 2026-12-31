# Mission Prompt — Bidirectional Neural Residual Self-Abstraction

- **Date (UTC):** 2026-12-31
- **Research Branch:** `bidirectional-neural-hasa` (branched from `origin/hasa-v1-rc1` @ `fed52a7a`)
- **Research Commits:**
  - `650b3eec` — Add opt-in Bidirectional Neural Residual Self-Abstraction for H-ASA (`san/hasa/bidirectional_residual.py`, `san/hasa/__init__.py`, `tests/test_bidirectional_residual_hasa.py`)
  - `bdf8dd64` — Add bidirectional neural residual benchmark, diagnostics, figures, and 4-page brief (`benchmarks/bidirectional_neural_hasa/`)
- **Verification:** `144/144` tests passing (`pytest tests/ -q`), `315` matched-budget benchmark runs (`9` regimes × `7` arms × `5` seeds), Law-3 24-decoy stress test, visually inspected 4-page PDF brief.

## Verbatim User Prompt

> Mission — Bidirectional neural residual self-abstraction.
>
> Extend HASA so that it can retain a predictive neural residual alongside its interpretable abstractions. Maximise predictive performance while progressively transferring economically abstractable mechanisms into explicit, reusable representations.
>
> The two representations should actively support each other. Inject interpretable features into neural learning, and use neural discoveries to propose new abstractions. Rebalance their contributions after each revision. Preserve complementary interactions, weak mechanisms and reversibility.
>
> Investigate when abstraction reduces the complexity of the remaining neural problem, and whether this enables discoveries that neither approach achieves alone. Treat currently unexplained structure as an opportunity for future abstraction.
>
> Review existing Crystal–Fluid, Neural Pioneer, feature injection, Layer Cake and Red Plenty work before introducing new machinery. Keep the implementation opt-in.
>
> Compare against matched-budget neural-only, symbolic-only, conventional residual stacking and one-way feature injection. Include leakage controls, nulls, interaction-only signals and distribution shifts. Measure predictive performance, catastrophic errors, interpretable coverage and remaining neural complexity.
>
> Develop the finite mathematical framework where useful. Start with inexpensive discriminating experiments. Preserve negative results, code, seeds and verbatim prompts on appropriate branches. Do not claim novelty or breakthroughs. Submit the most promising results for independent evaluation.
