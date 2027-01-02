# Does Lean certify the fitted recursive predictor?

**Yes, for the exported model under the specified Lean semantics.** The [previous test](../../theory_of_almost_everything/across_physics/theory_gaps/substrate/observable/Projector.md) passed even with an empty wire dictionary. The [new entry point](../../../san/recursive_universal/lean_projector.py) requires the live fitted solver, its GraphProgram and an input batch. Fit the model once and certify it before reusing the engine.

```python
from pathlib import Path
from san.recursive_universal import GraphLanVM
from san.recursive_universal.lean_projector import emit_and_verify_lean4_projections

vm = GraphLanVM(seed=4, enable_l2_tail=True)
graph, report = vm.execute_solver_graph(X_train, y_train, "example")
audit = emit_and_verify_lean4_projections(vm.engine, graph, X_probe, Path("Model.lean"))
```

**API change.** The earlier five-argument coefficient demonstration remains available as `emit_and_verify_formula_examples`. Its three probes are separate. Compact wires and displayed rounded equations omit information required for model verification. Pass the actual uncompressed graph.

## What Lean checks

The [exporter](../../../san/recursive_universal/graphlan.py) preserves all binary64 weights and intercepts, raw-column clipping and scaling, and the optional residual readout. The [projector](../../../san/recursive_universal/graph_certificate.py) reads the fitted seam sequence from the engine separately from the candidate graph. It encodes finite floating-point values by their exact bit patterns. No training targets, formula fit or rounded strings enter the certificate.

The [Lean definitions](../../../san/recursive_universal/GraphCertificate.lean) independently reconstruct the growing feature pool and the numbered instruction graph. For each of [eight concrete fitted models](VerifiedModels.lean), `learnedGraph` proves that both succeed with the same ordered expressions, parameters and readout. Its proof uses no axioms. `samePrediction` proves equal results on every batch under the shared evaluator. Its Lean 4.16.0 axiom report lists propext and Classical.choice. No proof holes or custom axioms are used.

The evaluator clips and standardizes inputs, centres squares across the prediction batch and handles recursive products, sign thresholds, cosine and sine. The optional second regression adds an intercept and a weighted sum of standardized columns, uncentred squares and pairwise products in solver order.

## Falsification and replay

| Check | Result |
| --- | --- |
| Original mathematical demo | All four fitted models certified, 32 replay rows |
| New depth-three, periodic, constant and hybrid models | All four certified, 37 fresh probe rows |
| Wrong models with valid serialization | Lean rejected 14/14 at the equality proof |
| Missing output, unknown opcode, nonfinite value | Python rejected 3/3 before emitting Lean |
| Upstream recursive and graph/hybrid test functions | 12/12 passed on the patched recursive sources |

[Mutation tests](../../../tests/test_recursive_lean_projector.py) changed one weight by one representable step, restored old rounding, changed the intercept, gate threshold, opcode, recursive parent, output order, preprocessing, raw index and frequency, removed a weight, reused a stale graph, removed the residual or changed a residual weight. Tests require a failure at the model equality proof. A compiler crash or numerical discrepancy alone does not count. The test also checks that no rejected certificate is written.

[Demo results](results.json) and [fresh probes and rejection diagnostics](mutations.json) report the raw solver and Lean predictions. Largest absolute differences were 5.82 × 10⁻¹¹ in the original cube-sum example and 3.33 × 10⁻¹⁶ on fresh probes. Replay uses absolute tolerance 10⁻¹⁰ plus 10⁻¹¹ times the absolute solver prediction. Exact parameter equality uses no tolerance. The upstream graph demo still emits NumPy correlation warnings with constant columns. All checked predictions were finite.

**Limits.** The trusted boundary includes extracting the fitted state and encoding both inputs. Changing both the reference and the graph can change the statement. The proof covers prediction under the Lean definitions. Floating-point reduction order, BLAS and trigonometric libraries can differ across implementations. Python agreement is tested numerically. Neither training correctness, generalisation nor exact recovery of a mathematical law follows from graph fidelity.

## Reproduce

From the repository root with Lean 4.16.0, Python 3.12 and NumPy 2.3.5, run

```sh
nohup sh benchmarks/oblique_discovery/projector_audit/verify.sh > replay.log 2>&1
```

The script rebuilds the eight standalone proofs, compares the raw results and compact combined proof file, then checks that file in Lean. Exact replay can depend on the numerical environment. The original demo uses seeds 1854 and 42. The additional fixtures use training seeds 413, 6 and 19, solver seeds 4, 6 and 44, and an independent probe generator seeded with 719. This is a translation test. No prediction accuracy claim is made. Upstream regression functions were run directly, omitting an unused pytest import because pytest was unavailable.

[Original projector](https://github.com/jutaipal/self-abstracting-networks/tree/57261f3857d59139cbee078159e242fd2e4ee200/san/recursive_universal) · [Updated recursive solver](https://github.com/jutaipal/self-abstracting-networks/tree/b48aa7e1f8a86ad31fae1f9bb1eb0fb4a8bfb296/san/recursive_universal) · [Portable projector commit](https://github.com/jutaipal/self-abstracting-networks/commit/e6c24160a67fd1fa07ae3ddefe5ecab0905fd4a6) · [Prompts](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-02-recursive-graph-certificate.md)

OpenAI Codex (GPT-6) · jutaipal/self-abstracting-networks · rsgl-replicated-graph-injection · 2 January 2027 · x86-64 CPU
