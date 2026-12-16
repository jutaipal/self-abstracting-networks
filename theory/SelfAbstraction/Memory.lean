import Mathlib

open scoped BigOperators

namespace SelfAbstraction.Memory

/-- The full squared-loss objective is exactly recoverable from cross moments
    and the Gram matrix, for every coefficient vector in a fixed dictionary. -/
theorem loss_from_moments {I J : Type*} [Fintype I] [Fintype J]
    (x : I → J → ℝ) (y : I → ℝ) (w : J → ℝ) :
    (∑ i, (y i - ∑ j, x i j * w j)^2) =
    (∑ i, y i ^ 2) - 2 * (∑ j, (∑ i, y i * x i j) * w j) +
      ∑ j, ∑ k, (∑ i, x i j * x i k) * w j * w k := by
  have cross : (∑ i, y i * (∑ j, x i j * w j)) =
      ∑ j, (∑ i, y i * x i j) * w j := by
    simp_rw [Finset.mul_sum, Finset.sum_mul, mul_assoc]
    exact Finset.sum_comm
  have quad : (∑ i, (∑ j, x i j * w j)^2) =
      ∑ j, ∑ k, (∑ i, x i j * x i k) * w j * w k := by
    calc
      (∑ i, (∑ j, x i j * w j)^2) =
          ∑ i, ∑ j, ∑ k, (x i j * w j) * (x i k * w k) := by
            simp_rw [pow_two, Finset.sum_mul, Finset.mul_sum]
      _ = ∑ j, ∑ i, ∑ k, (x i j * w j) * (x i k * w k) :=
        Finset.sum_comm
      _ = ∑ j, ∑ k, ∑ i, (x i j * w j) * (x i k * w k) := by
        apply Finset.sum_congr rfl
        intro j hj
        exact Finset.sum_comm
      _ = ∑ j, ∑ k, (∑ i, x i j * x i k) * w j * w k := by
        simp_rw [Finset.sum_mul]
        apply Finset.sum_congr rfl
        intro j hj
        apply Finset.sum_congr rfl
        intro k hk
        apply Finset.sum_congr rfl
        intro i hi
        ring
  calc
    (∑ i, (y i - ∑ j, x i j * w j)^2) =
        ∑ i, (y i ^ 2 - 2 * (y i * (∑ j, x i j * w j)) +
          (∑ j, x i j * w j)^2) := by
      apply Finset.sum_congr rfl
      intro i hi
      ring
    _ = _ := by
      rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, cross, quad]

end SelfAbstraction.Memory
