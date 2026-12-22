# Interaction pilot
Executed interaction_pilot.py with OPENBLAS_NUM_THREADS=1, seeds 51000–51019, same-seed equality passed. Columns: recovered true coefficients, nominated structurally inactive coefficients, clean test MSE. Rows: one-hit, two-hit, corrected two-hit, dense ridge.
Signal:
8 144.65 .037439967
8 51.9 .0144170937
8 12.45 .00487371363
8 772 .253868259
Null:
0 37.75 .00964948439
0 .75 .000230672065
0 0 0
0 780 .256859565
Dense ridge penalty fixed at 1, not tuned; comparison is exploratory. Marginal scores are confounded by overlapping interactions, and normal approximation is not a formal conditional FWER guarantee. False candidates are nominations, not necessarily significant fitted effects. Oracle binary features, no neural graph learning.

# Collision theorem
For iid categorical observations Z_1,...,Z_n with probabilities p_i, let C=sum_{a<b} 1[Z_a=Z_b]. Independence gives E[1[Z_a=Z_b]]=sum_i p_i^2. Linearity gives E[C]=choose(n,2)*sum_i p_i^2. Markov gives P(C>=1)<=E[C]. Uniform p gives choose(n,2)/M. For a fixed true signature of probability q, the count is Binomial(n,q), hence probability of at least two hits is 1-(1-q)^n-nq(1-q)^(n-1). These are exact analytical statements under iid sampling. Lean is not installed in the execution environment; no machine-checked proof claimed.

Next: condition on active features before nomination; compare against tuned ridge, lasso and iterative residual selection; vary signal strength and dependence; use independent permutation calibration.
