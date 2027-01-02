import Transfer
namespace Transfer

-- A minimization over separately coded forecast and current coordinates.
def Least (r e b : Nat) :=
  Covers 8192 r e (2^b) ∧ ∀ i : Nat, Covers 8192 r e (2^i) → b ≤ i

theorem scalarCheck (r e b w gap : Nat)
    (positive : 0 < w) (space : 8192 ≤ w * 2^b)
    (cover : r + w / 2 ≤ e) (separate : 2*e < gap+2*r)
    (lower : 2^(b-1) * gap < 8192) : Least r e b := by
  refine minimum positive space cover separate ?_
  intro i lt
  have h : 2^i ≤ 2^(b-1) := Nat.pow_le_pow_right (by decide) (by omega)
  exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_right gap h) lower

def LeastPair (r e bits : Nat) :=
  (∃ a b : Nat, Covers 8192 r e (2^a) ∧ Covers 8192 0 e (2^b) ∧ bits = a+b) ∧
  ∀ i j : Nat, Covers 8192 r e (2^i) → Covers 8192 0 e (2^j) → bits ≤ i+j

theorem combine {r e a b : Nat} (u : Least r e a) (v : Least 0 e b) :
    LeastPair r e (a+b) := by
  exact ⟨⟨a,b,u.1,v.1,rfl⟩, fun i j p q => Nat.add_le_add (u.2 i p) (v.2 j q)⟩

-- The premise for application is a radius of 337 mm/s². It is not
-- deduced from mechanics. Merge factors are 4 then 4, and 1 then 2.
theorem conditionalWidths :
    LeastPair 337 375 11 ∧ LeastPair 337 500 9 ∧ LeastPair 337 1000 6 := by
  refine ⟨combine (a:=7) (b:=4) ?_ ?_,combine (a:=5) (b:=4) ?_ ?_,
          combine (a:=3) (b:=3) ?_ ?_⟩
  · apply scalarCheck _ _ _ 64 77 <;> decide
  · apply scalarCheck _ _ _ 512 751 <;> decide
  · apply scalarCheck _ _ _ 256 327 <;> decide
  · apply scalarCheck _ _ _ 512 1001 <;> decide
  · apply scalarCheck _ _ _ 1024 1327 <;> decide
  · apply scalarCheck _ _ _ 1024 2001 <;> decide

theorem shortVersusLong (n : Nat) :
    total 96 n 11 9 6 < total 80 n 12 9 6 ↔ 16 < n := by
  unfold total
  omega

#print axioms scalarCheck
#print axioms combine
#print axioms conditionalWidths
#print axioms shortVersusLong
end Transfer
