# Conditional exploration

A nuisance feature with coefficient of order A incurs a ridge gradient of
order λA. Even the population optimum moves. For two centred columns with
Gram [[a,c],[c,b]] on mean loss and true coefficients (A,0), the second
ridge coefficient is c λ₁ A / ((a+λ₁)(b+λ₂)−c²). Collinearity amplifies
the spillover. If angles can move, one can also trade a change in a
dominant feature against a weak direction. Hence the lower ridge controls.

## The unpenalised question and the penalised prediction

Fix centred H, Y, H angle derivatives D and positive sum-scale penalties L.
For column hⱼ let Mⱼ = I − H₋ⱼ (H₋ⱼᵀH₋ⱼ + L₋ⱼ)⁻¹ H₋ⱼᵀ.
It discounts predictable responses along rival directions. In the limit of
unpenalised full-rank rivals it projects orthogonally to their span. Raw
features may overlap. For each column ask what it could predict, even
when its current permission is almost zero.

    d = hᵀ M h + ε       a = hᵀ M Y        b* = a / d
    score = ||a||² / (d σ²)

With ε=0 the gain in profiled penalised residual sum of squares is exactly
||a||²/d. The positive floor is a small prior for near-zero columns.
For fixed rivals, known variance and independent Gaussian outputs,
marginalising a coefficient under N(0, g σ² / d) in the whitened regression
(ε=0) gives log likelihood ratio ½ [r score − p log(1+g)] by completing
the square, r=g/(1+g). Use g=16, prior odds 1/q for q candidates and
a common estimate of residual variance. Turn the resulting probability
times r into a shrinkage factor α. Conditional on unchanged competitors
this is the posterior mean multiplier. Set next penalty to
ε + d(1−α)/(α+10⁻⁶) and refit all columns jointly. This step is smooth
and reversible in support. It is an empirical approximation with estimated
noise and moving rivals, with no claim of calibrated posterior probabilities
or false discovery rates. Only training data enter the update.

## Two paths with one set of moments

For each candidate use the derivative of its own profiled half-gain, holding
rivals fixed, and the positive variable-projection Gauss–Newton curvature

    gradient = ⟨Dⱼᵀ Mⱼ (Y − hⱼ b*), b*⟩
    curvature = (Dⱼᵀ Mⱼ Dⱼ − (Dⱼᵀ Mⱼ hⱼ)²/d) ||b*||².

Set the noise-scaled prior precision to σ²/(.25 rad)² and shrink displacement
toward zero. Use the parent smooth trust step .35 tanh(.8 δ/.35).
Supplied columns follow the predictive coefficients. Four inherited anchor
steps precede four simultaneous revision steps. All scores and permissions
are recomputed after the last revision. There is no irreversible deletion,
no true feature identity, and no derivative through a hard decision.
The map is differentiable at nonsingular positive penalties for positive
residual degrees of freedom. NumPy evaluates a finite unroll. This does
not imply global descent or a trained outer loop.

For C=(HᵀH+L)⁻¹, B=CHᵀY, R=Y−HB, c=Cⱼⱼ and z=(CHᵀD)ⱼⱼ,
the inverse after deleting j is C−C[:,j] C[j,:]/c. Thus

    a = Bⱼ/c
    d − ε = (HᵀH − HᵀH C HᵀH)ⱼⱼ / (Lⱼⱼ c) = 1/c − Lⱼⱼ
    DⱼᵀMⱼ(Y − hⱼ b*) = DⱼᵀR + (z/c)(Bⱼ − b*)
    DⱼᵀMⱼDⱼ = DⱼᵀDⱼ − (DᵀH C HᵀD)ⱼⱼ + z²/c.

The code evaluates all columns in parallel using matrix products, without
forming n by n matrices. Runtime is O(nm²+m³+nmp) for m columns and p
outputs per step. Tests compare these identities to direct residualisation.
