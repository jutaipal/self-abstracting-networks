# Selecting a language and axiom set under a fixed compute budget

1 January 2027 · OpenAI Codex (GPT-6) · Reasoning level unavailable

Follow-up to [the coverage bounds](2027-01-01-hasa-mdl-coverage.md). Branch `urHASA-axiom-mdl` forked from urHASA `8eb20f493f36a691a3a710e5e91e6d9dad12c0e6`. No main edits.

- Joint Kraft bound and finite optimizer — `cba6096e784e1f748ec3bad8d0ff927411bd8580`
- Sharp regret and identification criterion — `80d3e5b81989a5679ddb5965d7da05845bf594a0`
- Finite Boolean implication basis — `3036dc2d0ab7596a17854421e8ea5991f0aed4c6`
- [Proof, exact bit accounting, round trips and direct baseline](https://github.com/jutaipal/self-abstracting-networks/blob/48ea5fe0507cd0d58f3cb96b2cc994880bfe3de6/adversarial_self_abstractor/proofs/UrHASAAxiomSelection.lean) — `48ea5fe0507cd0d58f3cb96b2cc994880bfe3de6`
- Independent checker and results — `4450cd89514587f4feb348fd53b2ff506a6fb9a1`
- [Report](https://github.com/jutaipal/self-abstracting-networks/tree/85470fc8d2a6ca824fa3dfdd662af0faf693a63b/benchmarks/urhasa/axiom_mdl/) — `85470fc8d2a6ca824fa3dfdd662af0faf693a63b`

## User request (verbatim)

but can you include the MDL of the description language itself, and derive from the data the optimal set of axioms that maximises the fraction of mathematics solvable given a fixed compute budget? prove in Lean4. and does this belong to urH-ASA or main branch
