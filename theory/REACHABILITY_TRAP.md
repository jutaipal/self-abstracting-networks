# Minimal reachability counterexample: the two-context sign trap

A communication example for the reachability strand. Strengthens
[Shared computation trap](SHARED_COMPUTATION_TRAP.md) with an exact
global optimum and a reproducible comparison. The data are noiseless
and all four target entries are observed. The correct rank-one
function is therefore identifiable; there is no information-theoretic
obstruction. This example isolates reachability, not statistical
overfitting or few-shot transfer.

## Same data, same objective, same final model class

Predict a 2-by-2 matrix as u v^T, u=(a,b), v=(c,d).
Every observed target is +1. Weight the diagonal responses four
times more than the cross responses. Use the same objective for
all algorithms:

    L = ((ac-1)^2+(bd-1)^2)/2
        + ((ad-1)^2+(bc-1)^2)/8
        + 3/128*(a^2+b^2+c^2+d^2).

The rank-one all-positive function is representable. The objective
has the strict nonzero local minimum

    (a,b,c,d)=(3/4,-3/4,3/4,-3/4).

It predicts +9/16 on the diagonal and -9/16 off it. Its loss is
875/1024 = .8544921875. As proved in SHARED_COMPUTATION_TRAP.md,
the full Hessian is positive definite (smallest eigenvalue 3/32),
and the loss rises strictly throughout a sufficiently small
neighborhood. In particular, sufficiently small-step gradient
descent from a neighborhood is trapped, even with unlimited
iterations. This is not an exact-zero initialization.

## Exact global minimum, proved by squares

Set p=77/80. For arbitrary real factors, direct expansion yields

    L - 471/5120 =
      ((ac-p)^2+(bd-p)^2)/2
      + ((ad-p)^2+(bc-p)^2)/8
      + 3/160*((a-c)^2+(b-d)^2)
      + 3/640*((a-d)^2+(b-c)^2).

Every term is nonnegative. Equality is attained by
a=b=c=d=sqrt(p), or their common negative. These are the only
equality cases: the last two terms require all factors equal;
the first requires their squared value p. The global optimum
has all entries p, not exactly 1, because of the shared
regularizer. The true noiseless target all ones is representable;
the global regularized optimum is slightly shrunk.

This exact certificate excludes objective-induced omission as
an explanation of the failure. The trap loss is 875/1024, versus
471/5120 = .0919921875 globally, an exact gap of 61/80=.7625.
The loss ratio is about 9.29. The off-diagonal responses have
the wrong sign at the trap, not merely small magnitude.

## Escape by a coordinated change

Flip b and d together, preserving both diagonal computations
and the factor penalty. Loss decreases by 9/16 = .5625 at
the trap, to 299/1024 = .2919921875. Each individual
flip reverses a strong diagonal while improving one weak cross
prediction, and increases loss by 27/32 = .84375.

The general joint-flip improvement is -(ad+bc)/2, positive
when the two cross predictions have negative sum. One can
evaluate the candidate with the original objective rather than
requiring a true sign oracle. For this two-block example there
is only one distinct relative sign flip. This proposal is a
simple nonlocal sign-alignment operation; a conventional
optimizer permitted that operation can do the same thing.

An alternative interpretation is temporary expansion from rank
one to rank two: rotate the second row and column factors
together by angle theta in a new coordinate. The diagonal
predictions and factor norms remain fixed; the cross terms
multiply by cos(theta). At theta=pi the expanded representation
contracts back to rank one. The exact anchor-preserving path is
proved in ANCHOR_PATHS.md. Continuous rank-one changes cannot
reverse the relative sign without losing a positive diagonal
anchor somewhere. Rank-two expansion provides a route that
does not sacrifice either strong computation.

At the exact trap, the paired flip gives all factors +3/4.
Gradient descent initialized there follows a symmetric positive
trajectory and can converge to the certified optimum. No extra
training examples, information, or permanent parameters are
needed. The ability to propose such an edit in an unknown
large network is the open constructive problem.

## Numerical protocol

Before running: compare gradient descent (step .05, 2000 steps)
from 100 independent uniform perturbations of each factor in
[-1/64,1/64] about the trap. Then evaluate one coordinated
flip at its endpoint and, if it lowers the original loss,
run the same 2000-step gradient descent. Also test 100 random
uniform [-1,1] starts, and a positive symmetric initialization
as conventional controls. Count global solutions to absolute
loss tolerance 1e-7 and report the objective distribution,
wrong-sign predictions and gradient step budget. The paired
experiment deliberately starts in the proven trap basin; it
is not an estimate of how often real neural training gets
trapped. Restarts and suitable initializations can succeed.

## Limits

No universal impossibility for holistic learning: the trap is
relative to local dynamics and a specific initialization.
A globally optimized holistic learner, a sign-synchronization
method, spectral initialization, random restarts, or another
nonlocal method can escape. The example proves neither noise
rejection nor sample or compute superiority. Its role is to
make the path question precise and communicable. The four
reachability objectives must be evaluated separately on
long-tailed noisy mechanisms with unknown identities, matched
model classes, strong controls, and actual cost measurements.
