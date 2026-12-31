# Recursive SGL pilot · 31 December 2026

OpenAI Codex, GPT-6. Reasoning level unavailable. Research branch `sgl-recursion-cost-pilot` from `finite-hasa-certificates@357766bc3439126253da78ad32c8b9105218819c`. [Earlier programming discussion](2026-12-31-residual-dimension-and-graph-programs.md) · [Report, code and results](https://github.com/jutaipal/self-abstracting-networks/tree/e27a8c941b3526279e3adb0da03ca9c6f636316d/benchmarks/granularity_abstraction/recursive_sgl/)

- Frozen model, corpus and transfer protocol `2822303162eebcd90b8c2482afdc6f277c743a32`
- Transfer results and initial diagnostics `5c4fe78610052f691715d9b071edd8f49621678c`. The first seven-node query was outside G12's domain.
- Corrected 14-node query and rerun `d8616d6b515090fa01e24b988f812d0b3385caab`
- Equal total allowance, replay and proof `e27a8c941b3526279e3adb0da03ca9c6f636316d`

## Verbatim conversation leading to the pilot

Related neural residual and noise questions are included for context. They were outside this graph pilot.

```text
OK, but can we have neural residual? so HASA abstracts all it can and remainder exists as neural residual that cannot be solved? but balanced in the feature injection sense so that they support each other. just short review and prompt for gemini if more is needed
```

```text
OK, regarding the language, was my prompt OK?
OK, can you develop it into a programming language with graph primitives (or using the generalisation of primitive to graphs)? and then build it using HASA recursion? tell me if this makes sense, and if does, work independently for 3 hours. 
Do not think too long, my credits are running out
```

```text
OK, I also asked it to 
do not forget hypersphere subtraction to remove sampling noise. Can we also generalise this to the graph, can you strip ANN from sampling noise by something related to hypersphere subtraction? think first, tell me if my point makes no sense
does it make any sense or does it belong to the graph stuff thread? or different? rebuilding graph eliminating sampling noise from the model?
```

```text
OK, write plan
```

```text
OK, can you look very briefly at&#x20;

### **`hasa-graphlang@92a5ab0d`**

is the direction correct? I have only 11% left, so no long burn
```

```text
Should we build the model from the outset using self-abstracting graph language (SGL)? or just rewrite with backtracking? in short, please 7% left
```

```text
yes, recursion, I like it
```

```text
OK, wait for 2 hours 40 min, then solve please
```

## Verbatim research request for this run

```text
Continue the user's recursive self-abstracting graph language (SGL) work in jutaipal/self-abstracting-networks and report here. Check whether hasa-graphlang@92a5ab0d or a newer revision is available. If missing, proceed using finite-hasa-certificates at 357766bc3439126253da78ad32c8b9105218819c, benchmarks/granularity_abstraction/GRAPH_PROGRAM_SYNTHESIS.md and the available graph-writing work. Develop and test a concrete solution in a small, inexpensive reproducible research pilot. The goal is to build a problem-specific executable graph in SGL from the outset, allow reversible rewriting and backtracking, learn reusable graph primitives, and learn how to improve the language itself using HASA recursion. Address when to stop adding recursion by measuring the total cost of solving unfamiliar tasks including the cost of learning each level. Compare direct SGL construction with post-hoc rewriting and fixed primitives at matched budgets where feasible. Separate benefits from learned primitives, search policy and raw compute. Use fresh held-out tasks, appropriate ablations and counterexamples. Respect repository instructions, preserve research prompts verbatim on prompts and commit code, seeds, negative findings and results on a separate research branch. Leave main and other agents’ ongoing work untouched. Run external code using nohup. No expensive computation or paid escalation. If the interface indicates included credits are exhausted or payment is required, stop and tell the user. Give a concise report here of what worked, limitations, any untested parts and verified commit IDs.
```
