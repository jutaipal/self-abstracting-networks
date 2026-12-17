# Nonzero shared-computation trap: coordinated graph rewrite

**Strand B (optimisation tractability).** This example has exact population data, a known feature family, no noise and a fixed regularised objective. It is not a statistical discovery result. It extends the independent three-factor zero trap to shared interacting factors with all weights nonzero.

## Model

Two contexts and two response coefficients. Target matrix T is all ones; the rank-one predictor is uv^T with u=(a,b), v=(c,d). Loss:

L = [(ac-1)^2+(bd-1)^2]/2 + [(ad-1)^2+(bc-1)^2]/8 + (3/128)(a²+b²+c²+d²).

The diagonal observations have four times the weight of the cross-context observations. Ridge coefficient lambda=3/64. The observations are exact population targets, not fitted labels or independent noise. A predictor with all entries equal is representable. The signed solution (a,b,c,d)=(3/4,-3/4,3/4,-3/4) is stationary, has two incorrect negative predictions and is not globally optimal.

## Exact strict local minimum

Use signed perturbations a=r+x,b=-(r+y),c=r+z,d=-(r+w), r=3/4. The loss change has no linear term. Its quadratic term is

Q = (3/8) S + (1/8)(xz+yw) + (17/32)(xw+yz),

where S=x²+y²+z²+w². Since xy >= -(x²+y²)/2, Q >= (3/64) S. Equivalently the Hessian is positive definite (smallest eigenvalue 3/32). Cubic remainder is (3/4)[(x+z)xz+(y+w)yw]+(3/16)[(x+w)xw+(y+z)yz]. For all four absolute deviations <=1/32, (x+y)xy >= -(x²+y²)/32, hence cubic remainder >= -(15/512) S. Quartic terms are nonnegative. Thus L-L_trap >= (9/512) S, strictly positive away from the stationary point in this full-dimensional neighbourhood. This is an actual continuous strict local minimum at nonzero factors, not a one-swap trap or a zero initialization. Positive-definite Hessian implies a local attracting basin for continuous gradient flow and sufficiently small-step gradient descent (analytical dynamical consequence, not formalized here).

## Coordinated rewrite

Flip b and d simultaneously. Both high-weight diagonal predictions and squared norm stay identical. Loss decrease is -(ad+bc)/2, or 9/16 at the trap. Either individual sign flip instead increases loss (it reverses a high-weight diagonal). A coordinated finite structural proposal therefore improves the original objective without new data, new parameters, a change of regularizer, or temporary loss increase at the proposal endpoints. This is a parameter-sign rewrite for a rank-one shared model, not yet a general neural graph rewrite.

The local trap arises from incompatible signs of shared primitives across strongly weighted responses, while weak cross-responses support their unification. Multiplying the model's parameter magnitude does not change sign compatibility; this does not prove that every larger initialization fails. Conventional restarts, spectral initialization, explicit sign synchronization and other nonlocal methods may solve it. In this example a positive initialization or direct rank-one approximation can be sufficient. Features-first can provide complete context-response estimates then propose alignment of their shared factor signs. A general advantage under the same evidence and compute remains open.

## Why this matters

The previous independent triple-factor model could be escaped by larger initialization. Here the local minimum is at finite nonzero weights and involves genuinely shared computations. Individual corrections worsen the objective; simultaneous changes preserve existing strong features and restore weaker ones. This is a minimal analogue of a coordinated particular-to-general graph move, not a proof of a universal Hasse-space method. The evidence model contains no power-law tail yet. Next use multiple blocks with long-tailed cross-context importance, unknown feature identities, noisy observations and equal-budget conventional controls.

Lean: [SharedTrap.lean](SelfAbstraction/SharedTrap.lean), formal polynomial identities, full-dimensional strict local-gap certificate and coordinated improvement. Compilation status must be checked in CI. Previous Tractability and Identifiability modules passed CI at fe92e0b. No experiments claimed in this note.
