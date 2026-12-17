import Mathlib

namespace SelfAbstraction.AccessibleSignal

/-- The expected squared risk of one signal and m equally shrunk nulls.
    a2 and v are squared signal amplitude and observation variance. -/
def risk (a2 v m gs gn : ℝ) : ℝ :=
  a2 * (1-gs)^2 + v*gs^2 + m*v*gn^2

/-- A point that recovers q of the signal cannot beat the zero predictor
    if its unavoidable null variance already exceeds the signal energy.
    The spectral ordering gn >= gs is an explicit hypothesis. -/
theorem no_recovery_at_optimum (a2 v m q gs gn : ℝ)
    (ha : 0 ≤ a2) (hv : 0 ≤ v) (hm : 0 ≤ m)
    (hq : 0 ≤ q) (hsg : q ≤ gs) (hng : gs ≤ gn)
    (hcost : a2 < m*v*q^2) :
    a2 < risk a2 v m gs gn := by
  have hqg : q ≤ gn := le_trans hsg hng
  have hgn : 0 ≤ gn := le_trans hq hqg
  have hs : q^2 ≤ gn^2 := by
    nlinarith [mul_nonneg (sub_nonneg.mpr hqg) (add_nonneg hq hgn)]
  have hmul := mul_le_mul_of_nonneg_left hs (mul_nonneg hm hv)
  have h1 := mul_nonneg ha (sq_nonneg (1-gs))
  have h2 := mul_nonneg hv (sq_nonneg gs)
  unfold risk
  linarith

/-- Completing the square gives a lower bound for every global
    shrinkage level, including the equal-rate optimal level. -/
theorem square_identity (a2 c g : ℝ) :
    (a2+c)*(a2*(1-g)^2+c*g^2)-a2*c =
      ((a2+c)*g-a2)^2 := by ring

theorem global_risk_lower_bound (a2 c g : ℝ) (h : 0 < a2+c) :
    a2*c/(a2+c) ≤ a2*(1-g)^2+c*g^2 := by
  apply (div_le_iff₀ h).2
  have he := square_identity a2 c g
  have hp := sq_nonneg ((a2+c)*g-a2)
  nlinarith only [he, hp]

/-- If the observed signal is at most a+b, realised recovery implies
    a lower bound on the signal gain. This is independent of how time
    was selected. -/
theorem realised_gain (a b q g z : ℝ)
    (hab : 0 < a+b) (hg : 0 ≤ g)
    (hz : z ≤ a+b) (hrec : q*a ≤ g*z) :
    q*a/(a+b) ≤ g := by
  apply (div_le_iff₀ hab).2
  exact le_trans hrec (mul_le_mul_of_nonneg_left hz hg)

end SelfAbstraction.AccessibleSignal
