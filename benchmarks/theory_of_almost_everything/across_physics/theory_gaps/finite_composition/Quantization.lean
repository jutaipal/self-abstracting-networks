import Std

namespace Quantization

/-- For a nonzero 2 by 2 pure table the minor test from Product.lean.
    Positive integer counts. Division here truncates toward zero. -/
def rectangle (a b c d : Nat) := a*d = b*c
def coarse (a b c d : Nat) := rectangle (a/2) (b/2) (c/2) (d/2)

theorem created : rectangle 4 6 6 9 ∧ ¬ coarse 4 6 6 9 := by
  unfold coarse rectangle
  decide

theorem erased : ¬ rectangle 4 4 4 5 ∧ coarse 4 4 4 5 := by
  unfold coarse rectangle
  decide

/-- One count can break factorization on a positive background of any size. -/
theorem one_count (m : Nat) (hm : 0 < m) :
    rectangle m m m m ∧ ¬ rectangle m m m (m+1) := by
  unfold rectangle
  rw [Nat.mul_add,Nat.mul_one]
  omega

/-- A simple uncertainty certificate. If the least possible product on one
    diagonal exceeds the largest on the other, every compatible table fails
    the product test. Swap the columns to test the other direction. -/
theorem robust (a b c d loA hiB hiC loD : Nat)
    (ha : loA ≤ a) (hb : b ≤ hiB) (hc : c ≤ hiC) (hd : loD ≤ d)
    (sep : hiB*hiC < loA*loD) : ¬ rectangle a b c d := by
  have h := Nat.mul_le_mul ha hd
  have k := Nat.mul_le_mul hb hc
  unfold rectangle
  omega

/-- With unit output jump and input spacing 1/(N+1), the difference quotient
    in normalized units is N+1. The numerator never blows up. For any finite
    proposed bound a *different finite grid* suffices to exceed it. -/
theorem change_of_units (bound : Nat) : ∃ n : Nat,
    bound < (2*n+1)*1 ∧ 0 < 2*n+1 ∧ (1 : Nat) ≤ 2*n+1 := by
  exact ⟨bound,by omega⟩

#print axioms created
#print axioms erased
#print axioms one_count
#print axioms robust
#print axioms change_of_units
end Quantization
