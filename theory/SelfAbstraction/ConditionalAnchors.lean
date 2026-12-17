import Mathlib

open scoped BigOperators

noncomputable section

namespace SelfAbstraction.ConditionalAnchors

/-- Finite conditional probability weights, at one fixed lower-order input.
    A centered new computation leaves the old conditional response unchanged. -/
theorem conditional_anchor {I : Type*} [Fintype I] (p g : I → ℝ)
    (a : ℝ) (hp : (∑ i, p i) = 1) (hg : (∑ i, p i * g i) = 0) :
    (∑ i, p i * (a + g i)) = a := by
  calc
    (∑ i, p i * (a + g i)) =
        (∑ i, p i * a) + (∑ i, p i * g i) := by
      simp only [mul_add, Finset.sum_add_distrib]
    _ = a := by rw [← Finset.sum_mul, hp, hg]; ring

/-- A centered extension is orthogonal to any lower-order computation
    at the fixed input, not just to the current fitted anchor. -/
theorem conditional_orthogonal {I : Type*} [Fintype I] (p g : I → ℝ)
    (a : ℝ) (hg : (∑ i, p i * g i) = 0) :
    (∑ i, p i * a * g i) = 0 := by
  calc
    (∑ i, p i * a * g i) = a * (∑ i, p i * g i) := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i hi
      ring
    _ = 0 := by rw [hg]; ring

/-- Exact orthogonal squared-error decomposition of a centered residual. -/
theorem conditional_energy {I : Type*} [Fintype I] (p g : I → ℝ)
    (a : ℝ) (hp : (∑ i, p i) = 1) (hg : (∑ i, p i * g i) = 0) :
    (∑ i, p i * (a + g i)^2) = a^2 + (∑ i, p i * (g i)^2) := by
  calc
    (∑ i, p i * (a + g i)^2) =
        ∑ i, (p i * a^2 + 2*(p i*a*g i) + p i*(g i)^2) := by
      apply Finset.sum_congr rfl
      intro i hi
      ring
    _ = a^2 + (∑ i, p i * (g i)^2) := by
      have ha : (∑ i, p i * a^2) = a^2 := by
        rw [← Finset.sum_mul, hp, one_mul]
      have hc : (∑ i, 2*(p i*a*g i)) = 0 := by
        rw [← Finset.mul_sum, conditional_orthogonal p g a hg, mul_zero]
      rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ha, hc, add_zero]

/-- Finite-sample conditional least-squares gain. Here h is the inner
    product of the residual with an anchor-preserving feature; q is
    its squared norm (or squared norm plus a ridge coefficient). -/
def residualLoss (base h q a : ℝ) : ℝ := base - 2*h*a + q*a^2

theorem residual_complete_square (base h q a : ℝ) (hq : 0 < q) :
    residualLoss base h q a = base - h^2/q + q*(a-h/q)^2 := by
  unfold residualLoss
  field_simp [ne_of_gt hq] <;> ring

theorem residual_optimum (base h q a : ℝ) (hq : 0 < q) :
    residualLoss base h q (h/q) ≤ residualLoss base h q a := by
  rw [residual_complete_square base h q (h/q) hq,
      residual_complete_square base h q a hq]
  have hn := mul_nonneg (le_of_lt hq) (sq_nonneg (a-h/q))
  rw [sub_self, zero_pow (by decide : (2 : ℕ) ≠ 0), mul_zero, add_zero]
  linarith

end SelfAbstraction.ConditionalAnchors
