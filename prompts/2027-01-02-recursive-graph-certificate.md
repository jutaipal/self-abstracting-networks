# Certifying learned recursive H-ASA graphs

2 January 2027 · OpenAI Codex (GPT-6) · Reasoning level unspecified

[Research on rsgl-replicated-graph-injection](https://github.com/jutaipal/self-abstracting-networks/tree/e9daa7a47d9dbb23bffe02161a0a00ade9930ab4/benchmarks/oblique_discovery/projector_audit/) · [Previous audit](2027-01-02-observable.md)

```text
OK, can you fix the math to Lean4 projector so it verifies the actual learned recursive H-ASA graph, including the weights, and test that it rejects incorrect graphs? Commit on the same branch. Save credits
```

```text
can you check the recursive H-ASA branch?
```

## Research history

- [c6ac8b97](https://github.com/jutaipal/self-abstracting-networks/commit/c6ac8b97ed18433690906c7156a6e5c8a492a900) Stage original recursive solver, projector, demo and tests from recursive-sc-urhasa 57261f38 for a portable fix
- [ef035702](https://github.com/jutaipal/self-abstracting-networks/commit/ef03570297e605df00e7ad7db4d3dc37978e6f35) Sync unmodified recursive predictor with the optional L2 tail from recursive-sc-urhasa b48aa7e1
- [e6c24160](https://github.com/jutaipal/self-abstracting-networks/commit/e6c24160a67fd1fa07ae3ddefe5ecab0905fd4a6) Verify fitted recursive GraphLan programs and exact binary64 weights in Lean, including the hybrid residual
- [e9daa7a4](https://github.com/jutaipal/self-abstracting-networks/commit/e9daa7a47d9dbb23bffe02161a0a00ade9930ab4) Archive eight checked Lean models, independent prediction probes and 17 rejection controls

Checked recursive-sc-urhasa at [57261f38](https://github.com/jutaipal/self-abstracting-networks/commit/57261f3857d59139cbee078159e242fd2e4ee200) and [b48aa7e1](https://github.com/jutaipal/self-abstracting-networks/commit/b48aa7e1f8a86ad31fae1f9bb1eb0fb4a8bfb296). The projector changes are isolated in [e6c24160](https://github.com/jutaipal/self-abstracting-networks/commit/e6c24160a67fd1fa07ae3ddefe5ecab0905fd4a6).
