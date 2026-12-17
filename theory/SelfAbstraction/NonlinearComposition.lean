import Mathlib

noncomputable section
namespace SelfAbstraction.NonlinearComposition

/-- A pair interaction is isolated by subtracting the lower-order effects. -/
theorem pair_contrast (b a c p : ℝ) :
    (b+a+c+p)-(b+a)-(b+c)+b = p := by ring

/-- Extrapolation of an unobserved triple under a degree-two law. -/
theorem triple_composition (b a c d p q r : ℝ) :
    (b+a+c+p)+(b+a+d+q)+(b+c+d+r)-
      (b+a)-(b+c)-(b+d)+b =
    b+a+c+d+p+q+r := by ring

/-- An AND involving a missing TF is zero, independently of its coefficient. -/
theorem invisible_interaction (a b c v : ℝ) (h : a = 0 ∨ b = 0 ∨ c = 0) :
    v*a*b*c = 0 := by
  rcases h with h | h | h <;> simp [h]

/-- Two indistinguishable truths give a squared-error lower bound. -/
theorem indistinguishable_risk (pred truth v : ℝ) :
    v^2/4 ≤ ((pred-truth)^2+(pred-(truth+v))^2)/2 := by
  nlinarith [sq_nonneg (pred-truth-v/2)]

/-- Squared vertex weights for degree-two extrapolation. -/
def varianceFactor (k : ℝ) : ℝ :=
    k*(k-1)/2+k*(k-2)^2+((k-1)*(k-2)/2)^2

theorem variance_values :
    varianceFactor 3 = 7 ∧ varianceFactor 4 = 31 ∧
      varianceFactor 6 = 211 := by
  norm_num [varianceFactor]

/-- Projected transfer beats the full unbiased extrapolation
    precisely when discarded energy is smaller than saved variance. -/
theorem projection_tradeoff (q d r v V : ℝ) :
    q+r*v*V < d*v*V ↔ q < (d-r)*v*V := by
  constructor <;> intro h <;>
    linarith [show (d-r)*v*V=d*v*V-r*v*V by ring]

end SelfAbstraction.NonlinearComposition
