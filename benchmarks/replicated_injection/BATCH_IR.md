# Evaluating both versions of a graph edit in one batch

[batched_ir.py](batched_ir.py) accepts the actual typed RSGL v0.2 programs used by [graph_writer.py](graph_writer.py). Use it as an opt-in acceleration path for inference on equally sized graphs. It produces the two residual predictions expected by the active adviser. Cross-graph communication would invalidate the batching argument.

```python
from batched_ir import compile_recipe
predict = compile_recipe(recipe)
two_residuals = predict(adjacency, node_inputs)
unknown_sign = two_residuals.mean(axis=-1)
```

The reference combines B independent graphs of V nodes into a single block-diagonal adjacency. That allocation needs B²V² entries. The compiled evaluator keeps B×V×V, resolves lexical variables before sharing computations and executes the base and both edits together. Every supported node operation commutes with taking a disjoint union for finite nonnegative weights, subject to floating-point precision. A repeated neighbourhood average is evaluated once per distinct argument. A zero gate skips the edit. For 96 graphs of 24 nodes the dense block adjacency alone would require 40.5 MiB in binary64. The input batch is 0.422 MiB. These are allocation sizes, not process memory measurements.

## Equivalence and cost

[batch_ir_trial.py](batch_ir_trial.py) checks all 420 signed programs on each of three batches. These exercise distribution shift, masked and isolated nodes, clipping, weighted edges and both orientations. Largest absolute difference across 630 pairs was **3.56 × 10⁻¹⁵** or less. Rollback, lexical shadowing, a threshold tie and an unsupported operator were checked separately. A second pass reproduced [every error value](results/batch_ir.tsv.gz).

Median CPU milliseconds for an already prepared program, two signs and a base, seven alternating-order trials, single numerical thread, Intel Xeon Platinum 8370C. Timing includes constructing the reference graphs and returning predictions. The compiled case reuses its plan. The direct formula is specific to one fixed interior expression. [CPU and wall-clock samples](results/batch_ir.times).

| Graphs | Packed interpreter | Per graph | Batched plan | Direct formula |
|---:|---:|---:|---:|---:|
| 1 | .221 | .288 | .092 | .026 |
| 12 | 1.108 | 2.857 | .116 | .054 |
| 48 | 17.623 | 14.986 | .196 | .111 |
| 96 | 78.669 | 23.920 | .331 | .161 |

These are illustrative measurements under concurrent CPU work. They exclude compilation, training, acquisition and any file transport. The generic plan still costs more than the hand-written formula. This acceleration did not enter the locked numerical studies.

## Limits

The implementation accepts scalar input, variable binding, a small unary operator set, multiplication and adaptable shadows. Other operations raise explicitly. It returns values without a work meter, traces, edge fields or iteration. It checks the specific risk of computed mask inputs within 1e−11 of the threshold and raises for reference evaluation. This tolerance is a guard for these tests, not a rounding proof for arbitrary inputs. Use the original evaluator for disputed decisions or if the budget is defined in IR operations.
