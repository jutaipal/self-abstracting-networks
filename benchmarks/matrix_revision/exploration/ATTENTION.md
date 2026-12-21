# Averaging over revisable features

Second pilot on the same development seeds, retaining the first pilot
at commit 1a0a0c8. The initial bank is already close to the true weak
detectors. To test the necessity of revision, rotate **every** unlabelled
input pair by an independently random ±.35 radians (case wide). This
leaves every clean and noisy target and every intervention unchanged.
The true angle in the rotated coordinates is the original plus this
offset. A useful revision should improve held-out interventions and angle
error against a locked detector in this case. Check the unrotated case
separately. No true offset or support is passed to fitting.

## Attention update

After six projected Gauss–Newton steps on supplied features H,
residualise Y and each proposed alternative fⱼₜ against H with a small
ridge. Let Z and Qⱼₜ denote these residuals, with t indexing the same
nine fixed angular displacements for every candidate. For the model
without candidate j, form the partial residual
Rⱼ = Z − Σᵢ≠ⱼ Qᵢ Bᵢ. This subtracts the other candidates' current
predictions. It approximates conditioning on rivals and is cheaper
than profiling all rivals. Write Σ for the pooled covariance estimate
from current full residuals and dⱼₜ = QⱼₜᵀQⱼₜ + n ε. The matrix updates are

    Aⱼₜ = Qⱼₜᵀ Rⱼ
    Sⱼₜ = Aⱼₜ Σ⁻¹ Aⱼₜᵀ / dⱼₜ
    Lⱼₜ = log πₜ + r Sⱼₜ / 2 − p log(1+g)/2
    Wⱼ = softmaxₜ(Lⱼₜ)
    αⱼ = r sigmoid(logsumexpₜ(Lⱼₜ) − log q)
    B'ⱼₜ = αⱼ Wⱼₜ Aⱼₜ / dⱼₜ.

Here p counts outputs, q candidates, g=16 and r=g/(1+g). The normalised
discrete prior π is Gaussian with SD .25 on [−.5,.5]. See METHOD.md
for the Gaussian integral. The normalisation charges the directional
search. Duplicating every alternative with half prior mass has no effect.
W is permission to revise conditional on being present, α controls
prediction including a zero option. No single winner is chosen. Update
all blocks together, using the first proposal then three half steps.
Compress each to its W-weighted mean angle, fit its conditional response
against the other blocks with factor α, then refit the anchors for two
steps. This compression is approximate and may fail for bimodal weights.
The model represents transient alternative directions, with one final
detector per input. Permanent split and merge remain open.

The probe bank costs O(n q T (k+p)) operations using k supplied
columns and T alternatives. It never forms a q by q Gram. The separate
anchor stage uses k by k and p by p positive definite matrices. With
diagonal scaling S and V=SAS, start X=I/||V||F and iterate
X ← X(2I−VX), symmetrising in finite precision. In exact arithmetic
I−VX is squared at each step, so the initial error norm is
1−λmin(V)/||V||F < 1. After 18 rounds return SXS. Finite depth can
fail for ill-conditioned problems. Compare literal solves (dense).
No matrix solve is called by attend, including in anchor fitting.
Fixed iteration counts, positive ridges and smooth activation keep the
full map differentiable. This has no general speed guarantee.

Controls are locked (one alternative at zero), tied (shrink the final
angle by α), once (one proposal round), unconditional (omit projection
of alternatives from the proposal score), dense and the earlier controls.
These test different aspects. In particular tied still explores the
directions internally and only ties the final displacement. Compare
n=256 and 1024, wide, permutation, and weak null at the original seeds.
