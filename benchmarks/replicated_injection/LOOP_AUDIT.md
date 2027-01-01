# Independent contraction checks for the graph-language branch

This is an opt-in audit of the frozen [unified IR](https://github.com/jutaipal/self-abstracting-networks/blob/742df137a20bb0c209518a265008110540259ee6/san/lang/ir.py), blob 638bae9cba82497470a95d9f6d8b65089c1eab6e. No source change to that branch. The audit covers the one-register tanh family only. It is exploratory and separate from the locked transfer experiments.

## A reproducible false certificate

Use two nodes with averaging matrix [[.98,.02],[.02,.98]], zero drive, tanh_diff and alpha 1.01. The solver returns zero, an exact fixed point. At zero the Jacobian is 1.01 times the averaging matrix. The all-ones direction is amplified by **1.01**. Yet the pinned solver's 12-step estimate is **0.969764**, below the .985 cutoff, and its certified_contractive flag is true. A finite power estimate can be a lower bound. The branch's fallback only runs if the estimate is high. An exact spectral radius can also differ from a Euclidean operator norm on nonnormal matrices.

We reproduced the actual solver flag at batch index zero for every size and coefficient. For the other indices we evaluated its exact helper with that index's seed and reconstructed the known zero-state decision. Among 48 deliberately difficult size/index settings at 1.01, 32 would accept. These are constructed counterexamples with correlated settings, not a field failure rate. The new checker accepted all 48 stable .95 cases and declined all 48 unstable ones. A declined proof by itself says only **unresolved**. The unstable eigenvector here is independently known.

## A sufficient condition that checks itself

For the real update $T_i(u)=\tanh(\alpha (Au)_i+\beta f(u_i)+\gamma d_i)$, use the whole cube $[-1,1]^V$ or intersect it with a weighted maximum-norm ball of radius R about the returned state x. Let $w_i>0$ and $\|v\|_w=\max_i |v_i|/w_i$. The allowed scalar intervals give the derivative range of f exactly for the zero, logistic and cubic reactions. Call the preactivation z. Bound each derivative of z by a nonnegative matrix B, using $|\alpha A_{ij}|$ off diagonal and the maximum absolute value of $\alpha A_{ii}+\beta f'$ over the interval on the diagonal.

If $s_i$ is the largest displacement from the centre to either endpoint of the ith interval, define

$$m_i=\max(0, |z_i(x)|-(Bs)_i),\qquad
q=\max_i\frac{(Bw)_i}{w_i(1+m_i^2+m_i^4/3)}.$$

The mean value bound implies $|z_i(u)|\ge m_i$ on the box. The expansion of $\cosh^2(t)=(1+\cosh(2t))/2$ has nonnegative even coefficients, giving the denominator. Hence q upper-bounds the induced weighted Lipschitz constant everywhere on this convex set. The code requires $q<.985$ by default. The cube is invariant under tanh. For a local ball also require the weighted residual bound $e\ge\|T(x)-x\|_w$ to satisfy $e\le(1-q)R$. This establishes invariance by the triangle inequality, so the fixed point there is unique and the absolute maximum state error is at most $\max_i w_i\,e/(1-q)$. A local proof cannot exclude other solutions elsewhere. The norm being bounded is stated explicitly. This verifier does not certify the parent's 2-norm field.

[loop_check.py](loop_check.py) uses exact rational comparisons for finite stored inputs. It encloses tanh by reducing its exponential argument to [0,1], summing 28 Taylor terms with outward integer rounding, bounding the remaining tail geometrically, then squaring six times with outward rounding. A saturated tail uses $e^{64}>2^{64}$. Tests include 208 independent high-precision endpoint checks including edge cases, a near-zero counterexample, a weighted norm case and refusal of invalid inputs. This implementation is a small CPU verifier, not a Lean proof of transcendental arithmetic.

## Transport into the sibling solver

For 64 independent 24-node graphs, run baseline and both signs with and without a background drive under each reaction. This makes 1,152 solves, all returned as converged. The verifier established 384 global and 768 local bounds. The largest proved state error bound was $3.43\times10^{-10}$. The check took 22.3 s out of 27.0 s total. For 173 solves the reported norm was at least 0.00001 below an SVD calculation. On this ordinary panel the maximum SVD value was only .869 or less. The underestimation did not change any pass/fail decision there.

| Reaction | Gain at zero background | Gain with background |
|---|---:|---:|
| tanh diffusion | 0 | .000712 |
| Cubic | below 1e-30 | .002127 |
| Logistic | .001331 | .002339 |

Gain is the average squared norm per node of the even output difference. Odd symmetry about the operating point can erase the benefit even when the graph is nonlinear. These are exact-oracle comparisons for the numerically returned solutions, not learned support recovery. Only the tanh diffusion rows have a global uniqueness check here. The other rows compare the branches reached by the parent initialisation. Recompute with prepare_loop.sh and loop_trial.py. Raw settings and decisions are in results/loop_stress.tsv, results/loop.tsv.gz and results/nonlinear.tsv.
