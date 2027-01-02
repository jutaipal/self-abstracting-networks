# Does the projector certify the recursive solver?

**Follow-up** — The [weighted graph certificate](../../../../../oblique_discovery/projector_audit/README.md) addresses this finding. The audit below describes the original pinned version.

2 January 2027 · [Check](projector_check.py) · [Raw output and graph wires](projector.json)

**The example runs with RecursiveSCurHASA. Its Lean statements do not establish equivalence with the learned model.** I replayed the [runner](https://github.com/jutaipal/self-abstracting-networks/blob/57261f3857d59139cbee078159e242fd2e4ee200/benchmarks/oblique_discovery/run_recursive_math_to_lean4.py) and [emitter](https://github.com/jutaipal/self-abstracting-networks/blob/57261f3857d59139cbee078159e242fd2e4ee200/san/recursive_universal/lean_projector.py) on recursive-sc-urhasa. [GraphLanVM](https://github.com/jutaipal/self-abstracting-networks/blob/57261f3857d59139cbee078159e242fd2e4ee200/san/recursive_universal/graphlan.py) invokes the [recursive engine](https://github.com/jutaipal/self-abstracting-networks/blob/57261f3857d59139cbee078159e242fd2e4ee200/san/recursive_universal/solver.py) on each task. The emitted source matched the [committed Lean file](https://github.com/jutaipal/self-abstracting-networks/blob/ffe730d9b6115bdb6a65a3190a09f7d4d142e787/adversarial_self_abstractor/proofs/GraphLanProjectedMathAndWeisfeilerLemanTheory.lean) on unified-self-abstractor-api byte for byte. The runner's absolute output path was redirected to a temporary directory along with its JSON output. No upstream code was edited.

| Demo task | Reported depth | Reported confirmation R² | Input already available |
| --- | ---: | ---: | --- |
| Chebyshev T₂ | 2 | 0.9999 | x |
| Chebyshev T₃ | 2 | 1 | x and x² |
| Four times the sum of cubes | 2 | 0.9906 | n and n² |
| Six-cycle vs two triangles | 1 | 1 | Triangle walk count tr(A³) |

The table gives solver diagnostics. The graph data are permutations of two graphs. The scores do not measure transfer to new identities or new graph families. NumPy issued invalid-division warnings during correlation calculations. The graph test includes constant columns. Both replays produced the same finite scores.

## Which input does Lean check?

The demo separately fits integer polynomials of prescribed degrees 2, 3 and 4 by least squares using the first input column and **all** target rows. The coefficients fill predefined proof templates. For example, the fitted quartic is exact although the recursive cube-sum model reports R² = 0.9906. The graph theorem uses fixed Lean definitions of the two graphs. Lean checks universal algebraic statements and the specified graph comparisons. The three executable probes are additional spot checks.

| Emitter input | Result in Lean 4.16.0 |
| --- | --- |
| Learned wires and fitted coefficients | Compiled, five axiom reports and 3/3 probes passed |
| Empty wire dictionary, same coefficients | Same source after the opening comment, same 3/3 probes |
| Original wires, T₂ constant raised by one | Compilation rejected |

The learned wires enter the opening comment only. These controls discriminate checking the numerical formula from verifying the executed graph. They say nothing about automatic projection of the observable proofs, which were written directly in Lean.

**Goal** — Certify the recursive model. **Where I stopped** — Audited the existing projector. It does not consume an executable model in the theorem. **Clues toward a solution** — The independent fit can be exact while model predictions differ. **Likely unlock** — Give the learned graph, preprocessing and fitted weights a Lean evaluator with explicit numerical semantics. Prove equality or an error bound against that evaluator. **Smallest discriminating experiment** — Change one active graph operation while holding the formula fixed. A certificate for the original model should fail for a change that alters its predictions beyond the bound.

## Reproduce

Use Python 3.12, NumPy 2.3.5 and Lean 4.16.0. The data seed is 1854 and solver seed 42. Use the following two checkouts at these revisions.

- `recursive-sc-urhasa` at `57261f3857d59139cbee078159e242fd2e4ee200`
- `unified-self-abstractor-api` at `ffe730d9b6115bdb6a65a3190a09f7d4d142e787`

From this directory, pass the first checkout and second checkout's Lean file as absolute paths. For isolation the first needs only the runner and the four files in `san/recursive_universal` named `__init__.py`, `solver.py`, `graphlan.py` and `lean_projector.py`. The committed JSON records a strict local replay. Last digits of numerical fitting can depend on the linear algebra library.

```sh
nohup sh verify.sh "$RECURSIVE" "$UNIFIED/adversarial_self_abstractor/proofs/GraphLanProjectedMathAndWeisfeilerLemanTheory.lean" > replay.log 2>&1
```
