# Predicting the corruption count and buying evidence · 1 January 2027

Frozen after the Lean theory and synthetic smoke tests with deliberately
specified disagreement counts. This finite pilot separates statistical
calibration from optimisation conditional on a cap. No external data or
fitted predictor. All measurement costs below refer to unit prices except
for the two specified price perturbations.

1. With no archived evidence, zero tolerated calibration risk or too few
   full blocks for rank k, allow every measurement to be wrong. Use
   order-preserving, disjoint, equal-size blocks. The archive is historical
   and separate from current evidence. Never select blocks by outcome.
2. For independent binary flips, compute the exact marginal failure
   probability of the predicted cap with rational arithmetic, integrating
   over both calibration and target draws. Sweep H in {5, 10, 41}, archive
   sizes in {0, 4, 9, 19, 39} blocks, risk 1/10, flip probabilities 0,
   1/100, 1/20, 1/10, 1/4 and 1/2. Control with perfectly correlated
   within-pair errors and with a shift from clean readings to noise.
   Verify the finite rank inequality including ties. Compare to using
   the observed minimum disagreement count as a noise ceiling.
3. Generate 96 Boolean panels. Use seeds 91871, 91872, 91873 at flip rates
   1/1000, 6/1000, 11/1000 respectively. Cross all 16 left truth tables
   with two choices of weak cell (row 00 or 01). NOR on the right. One
   reading of the weak cell, five of each other cell across both tables.
   The pairing of Boolean values is hidden. Each panel has an independent
   archive of 19 blocks, each with 41 disjoint repeat pairs, and a fresh
   stream of 41 potential errors for 36 initial and up to five acquired
   observations. Keep archive pairs, observations, hidden evaluation keys,
   all seeds, inferred caps, actions, branch outcomes and raw scores.
   Check estimated coverage on the hidden truth. Failures outside the cap
   must remain in the denominator of the calibration test.
4. Freeze each panel's horizon and inferred cap before exploring budgets
   0 through 5, tolerances 0 and 1/4 and (repeat, fresh pairing) prices
   (1,1), (1,2), (2,1). Offer a remeasurement of the weak cell and a
   pairing query at 0. A pairing becomes a repeat once measured. Compare
   both first moves with unrestricted follow-up against an independent
   exhaustive oracle and its one-step greedy policy. Verify each feasible
   policy path against the same candidate tables and exposure budget.
   Report stops, strict preferences and ties separately. Describe
   overlapping budget rows without treating them as independent. Record
   rejected panels and enumeration limits. Re-run with a second hash seed.
