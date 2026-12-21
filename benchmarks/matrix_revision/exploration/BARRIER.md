# Why a gate on exploration can trap a detector

Let δₜ be any finite collection of d-dimensional proposal displacements
with fixed symmetric probabilities πₜ. Let ℓ(z) be a smooth log evidence
for the proposed feature z, conditional on its competitors. This can be
the Gaussian integral in JOINT.md or an externally learned score. For the
current descriptor z and scalar gate s∈[0,1] define

    Wₜ(s) ∝ πₜ exp ℓ(z + s δₜ)
    m(s) = Σₜ Wₜ(s) δₜ
    early displacement = s m(s).

The screen arm uses s equal to initial predictive support. The tangent
arm explores with s=1. Damped also explores at s=1, then multiplies the
final displacement by support recomputed after integration.

## Quadratic loss of mobility

Write V=Σ πₜ δₜ δₜᵀ. Differentiation of softmax gives

    m'(s) = Cov_W(δₜ, δₜᵀ ∇ℓ(z+sδₜ)).

At zero, m(0)=0 and m'(0)=V∇ℓ(z). Symmetry makes m odd, so for C³ scores

    s m(s) = s² V∇ℓ(z) + O(s⁴).

A non-asymptotic result only needs differentiability with bounded gradient.
If ||δ||≤R and ||∇ℓ||≤L on the segments, Cauchy–Schwarz bounds ||m'|| by
R²L, giving ||s m(s)|| ≤ s²R²L. For fixed support cap s₀ and gradient
bound over T rounds, total path length is at most T s₀²R²L. Escape over
distance D then requires T ≥ D/(s₀²R²L). This is a conditional lower
bound, not a convergence guarantee. There is no such universal claim
for arbitrary gating mechanisms, asymmetric proposals or exploding scores.

The integrated log evidence has the same problem. Let Z(s) be the
normalising sum before the softmax. Expanding exp ℓ and using symmetry,

    log Z(s) − ℓ(z) =
    s² [tr(V ∇²ℓ(z)) + ∇ℓ(z)ᵀ V ∇ℓ(z)]/2 + O(s⁴)

for C⁴ scores. A low initial probability leaves little opportunity to
improve either the representation or its evidence. A late gate acting
on predictions alone can still block noise at the output. Neither
theorem ensures a correct direction when information is absent. A
symmetric bimodal likelihood can give zero mean motion despite strong
evidence for two alternatives. In that case retaining multiple components
is preferable to averaging directions into a single point.

## A direct falsification opportunity

If the first detector is already close to truth, reducing motion may
help. Accordingly the rotation-by-method interaction is more informative
than a pooled win rate. The unrotated severe case gives little advantage
for broad exploration over screening. At the same sample size and with
the exact same outcomes, larger coordinate errors create a large
difference. The later independent comparison uses continuous errors.
The mathematics concerns the screen operation itself. It does not imply
that the original warm implementation obeys this particular scaling law.
