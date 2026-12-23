# Preserving distinct features while fitting overlapping responses

Let X contain n observations by d input scores, A the d by k initial
directions, and Y the n by t observed outputs. Fit centring and whitening
on training rows alone. Write Z for the whitened matrix, with ZᵀZ/n = I
on the supported subspace. For raw direction a the corresponding unit
direction in this space is proportional to T a, with ZT = X − mean(X)
up to the small singular values discarded for stability.

## Overlap and identity

Two different Autoseed motifs can light up the same examples. In score
space their standardised preactivation correlation is exactly the inner
product of their directions. WᵀW records these overlaps. Orthogonalising W
would change the features. Whitening only changes coordinates, provided we
also transform A. Retain the original anchors throughout optimisation.

For each unit anchor aᵢ let θᵢ be its smallest angle to another anchor.
Allow its learned direction wᵢ to move up to 0.45 θᵢ. By the triangle
inequality on the sphere, for every j ≠ i,

    angle(wᵢ, aⱼ) ≥ angle(aᵢ, aⱼ) − 0.45 θᵢ ≥ 0.55 θᵢ.
    angle(wᵢ, wⱼ) ≥ 0.10 angle(aᵢ, aⱼ).

Thus each feature remains closer to its own anchor, even if the original
features overlap strongly. This is a geometric guarantee in the empirical
input distribution. It does not guarantee distinct thresholded outputs,
nonzero effects, or preservation of a biological identity. For the fixed
0.35 radian control the nearest-anchor guarantee requires θᵢ > 0.70.
Adding a neighbour recomputes the adaptive caps, which can shrink an old
feature's permitted movement. The numerical constants are heuristics.

## Joint fitting

Use H = [1, ReLU(ZW − 0.7)], B = H⁺Y and R = Y − HB. Fit a linear head
exactly at each update, allowing correlated features to share credit.
The gradient comparator moves all columns by the projected negative loss
gradient. The joint update builds the local derivative J of the predictions
in all non-radial directions, after projecting out changes of B. Each
feature contributes a block of gated inputs multiplied by its output
profile. The damped Gauss–Newton step solves

    (JᵀJ + 0.005 n I) Δ = Jᵀ vec(R).

The off-diagonal blocks account for simultaneous corrections that explain
the same observations in the same output contexts. Retract to unit length,
apply the cap, refit B and backtrack on actual training loss.
This is a local approximation with a fixed active set. The hard cap is
enforced on the trial, not in the linearised solve.

## Can refinement explain a candidate?

Residualise a proposed response z against the existing head. If it vanishes,
it adds nothing to this linear readout. First consider one existing feature
with output profile a and allowed response changes in subspace U after
head projection. The least-squares projection of z bᵀ onto those changes is
(P_U z)(P_a b)ᵀ. By the product rule for the squared Frobenius norm, the
fraction left over for nonzero residualised z and nonzero a,b is

    1 − (‖P_U z‖² / ‖z‖²) (aᵀb)² / (‖a‖² ‖b‖²).

This is relative to the signal *after* fitting the existing head. For the
original unprojected candidate multiply by the fraction of input energy
that survived the head projection. The formula concerns a local linear
span, without a bound on step size. It gives no global identifiability
guarantee for a nonlinear network.

With many overlapping features, subtracting one projection per feature
can count the same signal twice. Instead let Q span the columns of J
and let D = z ⊗ I_t map any new output profile to its prediction.
For M = I − QQᵀ and r = vec(R), the extra training SSE reduction is

    (DᵀMr)ᵀ (DᵀMD)⁺ (DᵀMr).

The code uses only small candidate Gram matrices and products with Q.
Ordinary residual screening sets Q empty. The fully refitted proposal is
accepted only when the mean validation loss reduction exceeds two paired
standard errors across rows. This rule assumes independent rows, tests
one edit and supplies no calibrated error bound under repeated reuse.

## Computation and interpretation

The graph consists of thresholded units and weighted edges. The proposal
uses correlations of their prediction errors with input co-activation,
then tries a new unit and can revert. The matrix operations describe this
computation. No assumption about a brain computing a pseudoinverse follows.
A future test could replace the dense solve with iterated matrix products
and compare both trajectories at equal work.

The dense reference implementation stores a Jacobian with n t rows and
rank(X) k columns. For large banks first work on a small subset. The code
does not yet implement a scalable full-library solver, repeated recursive
edits, merges or direct changes to PWM columns.
