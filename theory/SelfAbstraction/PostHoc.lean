import Mathlib

open scoped BigOperators

namespace SelfAbstraction.PostHoc

/-- All input directions annihilated by the trained first layer are invisible
    to any subsequent computation of those layer outputs. -/
def read {I J : Type*} [Fintype I] (w : J → I → ℝ)
    (x : I → ℝ) (j : J) : ℝ := ∑ i, w j i * x i

theorem read_invariant {I J : Type*} [Fintype I]
    (w : J → I → ℝ) (x v : I → ℝ) (t : ℝ)
    (hv : ∀ j, read w v j = 0) :
    read w (fun i => x i+t*v i) = read w x := by
  funext j
  have hz : (∑ i, w j i * v i) = 0 := hv j
  unfold read
  calc
    (∑ i, w j i * (x i+t*v i)) =
        (∑ i, w j i * x i) + t*(∑ i, w j i * v i) := by
      rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro i hi
      ring
    _ = _ := by rw [hz, mul_zero, add_zero]

theorem downstream_invariant {I J : Type*} [Fintype I]
    (w : J → I → ℝ) (x v : I → ℝ) (t : ℝ)
    (hv : ∀ j, read w v j = 0) (f : (J → ℝ) → ℝ) :
    f (read w (fun i => x i+t*v i)) = f (read w x) := by
  rw [read_invariant w x v t hv]

/-- Exact residual cross moment for any current representation in a fixed
    broad dictionary. Reconstructible from its stored cross moment and Gram. -/
theorem residual_cross {I J : Type*} [Fintype I] [Fintype J]
    (x : I → J → ℝ) (y : I → ℝ) (b : J → ℝ) (k : J) :
    (∑ i, x i k * (y i - ∑ j, x i j * b j)) =
      (∑ i, x i k * y i) - ∑ j, (∑ i, x i k * x i j) * b j := by
  simp_rw [mul_sub, Finset.sum_sub_distrib, Finset.mul_sum]
  congr 1
  calc
    (∑ i, ∑ j, x i k * (x i j * b j)) =
        ∑ j, ∑ i, x i k * (x i j * b j) := Finset.sum_comm
    _ = _ := by
      apply Finset.sum_congr rfl
      intro j hj
      rw [Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro i hi
      ring

end SelfAbstraction.PostHoc
