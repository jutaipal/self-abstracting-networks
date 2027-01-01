# When is a proposed graph edit worth admitting?

Two tasks can share a computation while requiring opposite uses of its output. Discovery should specify signs **before** looking at the next split. Otherwise confirmation becomes a second estimation problem. A computation may be worth remembering even when the evidence is too weak to change today's prediction.

## 1. Freeze the prediction change

Condition on discovery, the frozen baseline $f$ and the confirmation inputs. Write $G_j=f_j-f$ for a complete oriented change in predictions. A column can span many rows, tasks, channels or graph nodes. Its orientation, relative task coefficients, insertion site and computation are fixed by discovery. For nonlinear graphs measure a whole-program forward difference at that site. The served prediction mixes the *outputs* of shadow programs.

Let $y=\mu+\varepsilon$, $r_*=\mu-f$, $r=y-f$. For nonzero columns set $u_j=G_j/\|G_j\|$ and $z_j=a_j\|G_j\|$ with $0\le a_j\le1$. Concatenate over the entire confirmation design. Define $Q=U^\top U$.

The reduction in expected total squared error at this fixed design, on new measurement noise with the same mean, is

$$D(z) = 2z^\top U^\top r_* - z^\top Q z.$$

The quadratic cost includes **every** cross term. Two changes of +4 each help alone when the target residual is +3, yet their sum raises squared error from 9 to 25. Also, halving an internal change before a square produces a quarter of its output effect at a zero baseline. A gate in output space cannot in general be pushed inside the graph.

## 2. A simultaneous lower bound

On **one** event $h_j\le u_j^\top r_*$ for all j,

$$D(z)\ \ge\ L(z) = 2h^\top z - z^\top Qz \quad\text{simultaneously for all }z\ge0.$$

Multiply each scalar inequality by a nonnegative number, sum and subtract the same cost. Choosing a subset, amplitudes or a refit **within the frozen cone** after observing confirmation is allowed. A new orientation or site needs a new bound. An opposite orientation can be included up front as another tested direction.

The solver maximises the concave lower bound in a box with L-BFGS-B. It rechecks the actual quadratic cost and rolls back unless the computed bound is positive beyond tolerance. Optimality is unnecessary for the inequality. With reserve $\rho\in(0,1]$, move towards the empirical optimum on accepted coordinates while retaining $L(z)\ge \rho L(z_0)$. The feasible segment is an interval by concavity. For a single unconstrained ray with $h>0$ the maximum-bound amplitude is h, yet all amplitudes between 0 and 2h have a positive certificate. Refit may mitigate excessive shrinkage. A positively weighted suppressor need not have positive marginal evidence.

## 3. Why the scores hold simultaneously

Assume independent, equal-variance Gaussian **scalar** errors conditional on design and training history. The mean may be arbitrary. Let P project onto a response-independent k-dimensional space containing all nonzero columns, with $k<n$. QR uses an orthonormal completion if columns are dependent. Set

$$S=\|(I-P)r\|/\sqrt{n-k},\quad h_j=u_j^\top r-S\,t_{n-k,1-\alpha w_j},\quad w_j>0,\quad \sum_j w_j\le1.$$

1. $u_j^\top\varepsilon/\sigma$ is standard normal, independent of $(I-P)r$ by orthogonality and joint Gaussianity.
2. In residual coordinates the latter norm is that of a shifted spherical normal. Rotate the shift onto one axis and condition on the other axes. Membership in a ball centred at zero then requires that the shifted coordinate lie in a symmetric interval. The centred Gaussian maximises that probability. Thus $S/\sigma$ stochastically dominates the usual central chi denominator divided by the square root of its degrees of freedom.
3. Each positive-tail exceedance therefore has probability at most $\alpha w_j$, with equality when there is no mean component outside the span. Sum the bounds. No independence across proposed directions is required.

The chance of admitting a **nonpositive joint improvement on this design** is at most $\alpha$. There is no guarantee that every activated coordinate is a true mechanism or that the gain generalises to new inputs. An imperfect baseline may itself be worth correcting under independence.

For repeated adaptive rounds use fresh confirmation and sum the budgets, e.g. $\alpha_t=\alpha/[t(t+1)]$. Reusing responses to change the candidates invalidates this argument. Dependence within sequences, tasks or graphs can invalidate scalar calibration. Whitening with known covariance bounds **whitened** loss. Estimating it from confirmation responses needs separate justification.

## 4. Extra guard for a complete null

With trained model and inputs fixed, permute intact exchangeable label rows and recompute $\max_j u_j^\top(y-f)$. Count ties against the observed score. The observed assignment plus B independent uniform permutations have exchangeable rank under the complete row-exchangeable null. The plus-one p-value is superuniform. Veto admission when it exceeds alpha. The intersection can only remove admissions. It does not repair partial-null confounding, nonlinear site errors, population drift or leakage. In PWM500 all eight channels move together.

## 5. Information costs and transfer

For known Gaussian variance, charge an external deployment cost of b bits by requiring $L(z)>2\sigma^2\ln(2)b$. This follows directly from the difference in Gaussian negative log likelihood divided by $\ln 2$. For one proposed direction of length d the largest certifiable gain is $2ha-a^2$ with $a=\min(d,\max(0,h))$. This gives a criterion for paying to cross a local barrier. Unknown variance requires a separate variance bound or a prespecified cost in loss units. A confirmatory test conditional on training does not encode a standalone model. The v0.5 description penalty and this rule answer different questions. All trials here charge zero external deployment bits.

Suppose two possible worlds have identical observed history and require changes +s and −s with equal probability in an unlabelled context. Every fixed transferred prediction q has average squared error $\|s\|^2+\|q\|^2$. Averaging over randomised predictors preserves the lower bound. Transfer of a graph can reduce search cost even while zero is optimal for its new coefficient. A context covariate or a few labelled anchors can break this symmetry.

## 6. Formal boundary

[JointAdmission.lean](JointAdmission.lean) proves the deterministic list-based identities, simultaneous implication and 10% reserve implication over integers with common denominators cleared. It also proves rollback, two failure cases and the cold-sign worst-case statement. The probability calculation above, numerical QR, floating-point optimiser, graph interpreter and estimators are outside the formal proof. [results/lean.txt](results/lean.txt) records the Lean 4.16.0 axiom audit. No admitted proofs, classical choice or extra axioms are needed.
