import Mathlib

open scoped BigOperators

noncomputable section

namespace SelfAbstraction.Reconstruction

/-- Squared loss over an arbitrary finite collection of predictions.
    Nonnegative weights can encode observation frequencies or noise precision. -/
def risk {I : Type*} [Fintype I] (w y f : I → ℝ) : ℝ :=
  ∑ i, w i * (y i - f i)^2

def blend {I : Type*} (f g : I → ℝ) (t : ℝ) (i : I) : ℝ :=
  (1-t)*f i + t*g i

/-- Exact quadratic interpolation identity: this is a function-space
    statement, not an assertion about linear interpolation of network parameters. -/
theorem blend_risk {I : Type*} [Fintype I] (w y f g : I → ℝ) (t : ℝ) :
    risk w y (blend f g t) =
      (1-t)*risk w y f + t*risk w y g -
        t*(1-t)*(∑ i, w i * (f i - g i)^2) := by
  unfold risk blend
  simp_rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i hi
  ring

/-- Any strictly better candidate predictor gives a path strictly below
    the old risk at every positive interpolation fraction up to one.
    The enlarged graph must be able to compute both endpoint functions. -/
theorem blend_strictly_better {I : Type*} [Fintype I] (w y f g : I → ℝ)
    (t : ℝ) (hw : ∀ i, 0 ≤ w i) (ht : 0 < t) (ht1 : t ≤ 1)
    (hbetter : risk w y g < risk w y f) :
    risk w y (blend f g t) < risk w y f := by
  rw [blend_risk]
  have hdiff : 0 ≤ ∑ i, w i * (f i - g i)^2 :=
    Finset.sum_nonneg (fun i _ => mul_nonneg (hw i) (sq_nonneg (f i - g i)))
  have h₁ : 0 < t * (risk w y f - risk w y g) :=
    mul_pos ht (sub_pos.mpr hbetter)
  have h₂ : 0 ≤ t * (1-t) * (∑ i, w i * (f i - g i)^2) :=
    mul_nonneg (mul_nonneg ht.le (sub_nonneg.mpr ht1)) hdiff
  linarith [h₁, h₂]

/-- For a jointly refitted endpoint whose residual is orthogonal to
    the difference between the endpoint predictions, the entire path
    has an exact squared-distance-to-optimum loss. -/
theorem refitted_path {I : Type*} [Fintype I] (w y f g : I → ℝ)
    (t : ℝ) (horth : (∑ i, w i * (y i - g i) * (f i - g i)) = 0) :
    risk w y (blend f g t) =
      risk w y g + (1-t)^2 * (∑ i, w i * (f i - g i)^2) := by
  have h : risk w y (blend f g t) =
      risk w y g - 2*(1-t)*(∑ i, w i * (y i - g i) * (f i - g i)) +
        (1-t)^2*(∑ i, w i * (f i - g i)^2) := by
    unfold risk blend
    simp_rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i hi
    ring
  rw [h, horth]
  ring

/-- Deterministic risk-interval acceptance rule. Independence or other
    valid adaptive inference is needed to turn interval coverage into
    a statistical guarantee; no such coverage is asserted here. -/
theorem certified_rewrite (old new lowerOld upperNew : ℝ)
    (hOld : lowerOld ≤ old) (hNew : new ≤ upperNew)
    (hsep : upperNew < lowerOld) : new < old :=
  lt_of_le_of_lt hNew (lt_of_lt_of_le hsep hOld)

/-- A population structural trap with a positive gap survives bounded
    errors in the support-risk estimates, including imperfect refits
    if those errors are included in the bounds. -/
theorem robust_order (old alt oldHat altHat eps gap : ℝ)
    (hgap : old + gap ≤ alt)
    (hOld : oldHat ≤ old + eps)
    (hAlt : alt - eps ≤ altHat)
    (hmargin : 2*eps < gap) : oldHat < altHat := by
  linarith

/-- No population truth is required by the accept rule, only valid
    interval bounds. Complexity can be charged separately as long
    as its actual difference is included in the certificate. -/
theorem complexity_certified_rewrite (old new lowerOld upperNew costOld costNew pen : ℝ)
    (hOld : lowerOld ≤ old) (hNew : new ≤ upperNew)
    (hsep : upperNew + pen*costNew < lowerOld + pen*costOld) :
    new + pen*costNew < old + pen*costOld := by
  linarith

end SelfAbstraction.Reconstruction
