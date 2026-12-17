import Mathlib

namespace SelfAbstraction.BoundaryEdits

/-- An additive correction is an exact split of the original feature.
    This is an identity, not a claim of improved prediction. -/
theorem split_correction (beta delta g c : ℝ) :
    beta * g + delta * c = beta * (g - c) + (beta + delta) * c := by
  ring

theorem chip (beta g c : ℝ) :
    beta * g - beta * c = beta * (g - c) := by
  ring

theorem buff (beta g c : ℝ) :
    beta * g + beta * c = beta * (g + c) := by
  ring

/-- Equal conditional effects can yield different marginal means. -/
theorem marginal_contrast (a b m n : ℝ) :
    (a + b * m) - (a + b * n) = b * (m - n) := by
  ring

theorem conditional_contrast (a c b m : ℝ) :
    (a + b * m) - (c + b * m) = a - c := by
  ring

/-- Cross-multiplied weighted merge cost, before dividing by p+q. -/
theorem merge_cost (p q a b : ℝ) :
    (p + q) * (p * a ^ 2 + q * b ^ 2) - (p * a + q * b) ^ 2 =
      p * q * (a - b) ^ 2 := by
  ring

theorem merge_cost_nonneg (p q a b : ℝ) (hp : 0 ≤ p) (hq : 0 ≤ q) :
    0 ≤ (p + q) * (p * a ^ 2 + q * b ^ 2) - (p * a + q * b) ^ 2 := by
  rw [merge_cost]
  exact mul_nonneg (mul_nonneg hp hq) (sq_nonneg _)

end SelfAbstraction.BoundaryEdits
