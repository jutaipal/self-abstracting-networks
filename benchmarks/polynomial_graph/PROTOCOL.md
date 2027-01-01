# Choosing a split for a polynomial graph

Frozen before running the comparison on 2027-01-01. Branch `math-graph-rank-splits` from `unified-self-abstractor-api` at `65ebd3ce548a2f71b6820e1cf6ae8c5597413342`. The question is whether searching for products of two polynomials in disjoint variables helps SAN write shorter executable graphs.

## Hypotheses

1. Coefficient rank gives the exact number of summands for a fixed sum-of-products grammar. The cheapest graph can still use a different partition or retain a sparse residual. A product with one exceptional coefficient tests the latter.
2. A mixed search should sometimes improve on Horner evaluation with common subexpressions. It will cost compilation time and may tie on unstructured data. Report the extra search separately. A short code for permuted coefficients is legitimate compression if the output is still exactly that permuted law.
3. Finite observations identify a polynomial only inside an agreed degree envelope. Check disjoint extrapolation points and include a polynomial vanishing on the entire observation grid to falsify unconditional identification.

## Small CPU check

- Four variables, degree at most two per variable. Use exact values on the 81 points of {0,1,2}⁴, with variable order scrambled. Use seeds 70101–70108. Cases per seed are a product, two products, a product plus one exception, and a within-table permutation of the product coefficients. Include a simple sparse control. Hold the evaluator and generator separate from the compiler. No learned selection or validation set.
- Compare direct monomials, all 24 Horner orders with node reuse and an option to factor out scalar content, and a portfolio including all seven nontrivial unordered cuts. Include full elimination without the intermediate residual options as an ablation. Charge each route using the same decodable program language. Count original inputs, rational parameters, all instructions and operands. Preserve actual winning programs. Record nodes, code bits, compile and execution times, memory and worst error. Use a second run to check deterministic results apart from timing and resource counters.
- Primary endpoint is encoded bits at exact identity. Check by expanding decoded programs over the rationals, plus evaluation away from the interpolation grid. A single changed coefficient on the exact path fails the trial. For an optional nonzero tolerance test, check the rigorous bound on the declared box separately. Include an example outside the box. No claims about learning from noise, biological prediction, real-number runtime accuracy or absolute Kolmogorov complexity.
