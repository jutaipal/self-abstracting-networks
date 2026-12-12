import Mathlib

-- Factoring a repeated computation preserves all outputs.
theorem shared_computation (a b c d : Bool) :
    ((a && b) || (a && c) || (d && b) || (d && c)) =
    ((a || d) && (b || c)) := by
  cases a <;> cases b <;> cases c <;> cases d <;> decide

-- Factoring a matrix of weights preserves the preactivation.
theorem factor_preserves {I K : Type*} [Fintype I] [Fintype K]
    (u : K → ℝ) (v : K → I → ℝ) (x : I → ℝ) :
    (∑ i, (∑ k, u k * v k i) * x i) =
      ∑ k, u k * (∑ i, v k i * x i) := by
  simp_rw [Finset.sum_mul, mul_assoc, Finset.mul_sum]
  exact Finset.sum_comm

-- A shared k-input computation used by q consumers saves edges
-- whenever q*k exceeds k+q.
theorem shared_edges_save (k q : ℕ) (hk : 3 ≤ k) (hq : 3 ≤ q) :
    k + q < k*q := by
  have h : 0 ≤ (k : ℤ) - 3 := by omega
  have h2 : 0 ≤ (q : ℤ) - 3 := by omega
  have hp := mul_nonneg h h2
  zify
  nlinarith

-- A greedy acceptance policy cannot increase cost.
def accept {G : Type*} (cost : G → ℕ) (old candidate : G) : G :=
  if cost candidate < cost old then candidate else old

theorem accept_nonincreasing {G : Type*} (cost : G → ℕ) (old candidate : G) :
    cost (accept cost old candidate) ≤ cost old := by
  unfold accept
  split <;> omega
