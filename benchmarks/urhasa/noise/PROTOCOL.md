# Finite experiment design pilot · 2027-01-01

Protocol recorded after unit testing, before the comparison run. This is a
finite correctness and design study. Some gates and unary cycles were used in
development. There is no fitted predictor, sampled population or significance
claim. The unit of comparison is the same initial evidence, catalogue, error,
prices and budget for every strategy.

- Enumerate all 16 Boolean left gates, each of the four possible omitted
  rows, and either NOR or NAND on the right (128 panels). A mask's bit i is
  its output on row i in lexicographic order. Measure available left rows
  twice and right rows four times. Flip one right answer, shuffle the
  measurements and keep the seeded inputs (91501). The global allowance is
  two false answers including the one already present. No anchors or
  equivalence prior. The true left gate is hidden from the solver. Each
  evidence pattern occurs with both possible hidden left bits. Keep those
  pairs for auditing and never treat them as independent observations.
- Freeze both directions of the binary joint semantic catalogue at fit.
  Score exact translation and at most one error per four valuations
  (e = 0, 1/4). Ask for the missing bit, the partner of 0 or one
  already measured left bit. All cost one. Compare budgets 0 through 5.
  Repeat the NAND to NOR, row 00 missing example with the partner costing
  two, budgets 0 through 8.
- Maximise guaranteed covered source profiles over feasible transcripts.
  Compare the returned policy to an independently enumerated optimum, the
  best nonadaptive multiset including repeats and a one-step greedy policy
  (maximise immediate worst coverage, then minimise worst total remaining
  noise slack plus live count, then use probe order, continue if affordable).
  Check every feasible branch and verify returned syntax in surviving
  worlds. Save per-panel values, first probes, budgets and policies.
- Stress check the partially observed opposite three-cycles (first two
  rows of each), noise one, unary tasks, e = 0 and 1/3. Compare with and
  without a supplied term-equivalence prior using all unit-price probes
  through budget four. Record a negative control with a deliberately
  permuted value grounding outside the noise bound. A false certificate
  there would refute any unconditional claim.
- Run the unit and regression tests and Lean audit. Replay the numerical
  run with a different Python hash seed and compare deterministic bytes.
  Record elapsed time and peak memory separately. Report ties and failures.
