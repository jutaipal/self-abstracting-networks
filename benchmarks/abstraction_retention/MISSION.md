# Mission Statement (Verbatim)

```text
here from Astra

Continue from `learn-abstraction-granularity@ca780e48`.

**Mission: Learn which abstractions are worth preserving for future problems, including those that provide little immediate compression or predictive benefit.**

Investigate whether SAN can learn the granularity, composition and retention of abstractions from experience across problems. Consider hierarchical composition, reversible decomposition, dormant abstractions and expected future utility. Use SAN itself to learn these decisions where advantageous.

Address the independent review findings:

- Fresh seeds 18071 and 22072 exposed a sum-versus-mean ambiguity on G9. Preserving both explanations and making one active query reduced RMSE from ~1.25 to <0.005. Generalize this principle to observationally equivalent algorithms.
- Correct the whole-program comparison. Preserve recursion, support arbitrary reasonable input arity and match computational budgets.
- Correct fixed-point certification. Empirical convergence on sampled graphs does not establish contraction. Test oscillation and batch independence.
- Distinguish actual description length from heuristic search incentives.

Attempt to overcome G11 and G12 through learned hierarchical composition without supplying their solutions. Include unfamiliar problem families, fresh seeds, null controls, strong baselines and ablations.

Prioritize rapid discovery and inexpensive falsification. Preserve promising alternatives under uncertainty. Distinguish exploration from acceptance.

Develop the mathematics where useful, formalize substantive results in Lean 4, and report limitations honestly. Preserve prompts verbatim, code, seeds, intermediate results and negative findings. Commit to a new research branch. Leave main unchanged.

You have freedom to choose the approach and to discover better objectives or methods consistent with the mission.
```
