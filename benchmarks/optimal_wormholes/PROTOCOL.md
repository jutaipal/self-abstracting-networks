# Optimal wormholes under finite resources

1 January 2027 • SAN mathematical research branch. The question is how an observed dataset determines a temporary or retained representation, its construction and its uses.

**Objective.** Minimise final description length with a hard compute budget and a hard error bound. Also solve the distinct minimum peak-cost question for a specified target. Use exact finite arithmetic. Charge a declared search budget separately from selected-path work. Report inability to run a planner separately from failure to find a feasible solution.

**Proof obligations.**

1. Return a legal route or certify infeasibility in a finitely branching edit system with strictly positive work per edit. Include doing nothing, cycles, temporary edits and retaining a new representation. Relate achievable peak caps to the optimum.
2. Synthesize an alternative from the observations, without a supplied list of templates. Optimise its simultaneous use, construction and retention against every legal template and use schedule in an explicit grammar. State the induction bias. Show how to compute the new representation even when it is absent from the input rows.
3. Identify the information limit with identical observations and incompatible continuations. Keep guarantees on supplied data separate from future prediction.
4. Run Lean with warnings as errors, audit the axiom dependencies and check the executable examples against independent exhaustive enumeration on a small domain. Include empty and zero budgets, ties, outliers, an order control, retention reversals and a case where the learned representation is unnecessary. Keep costs and negative results.

This is a mathematical result with a small constructive example. It does not change the SAN APIs or claim performance on biological data. Use Lean 4 core or Std, with no external proof packages.
