import Product

namespace Mixture
open ProductTest

/-- A single finite joint outcome table is always representable by a mixture
    of local deterministic answers. Use one hidden ticket type for each
    outcome pair with multiplicity equal to its count. -/
def tally : (n : Nat) → (Fin n → Nat) → Nat
  | 0, _ => 0
  | n+1, f => f 0 + tally n (fun i => f i.succ)

private theorem zeros (n : Nat) : tally n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [tally,ih,Nat.zero_add]

private theorem pick (n : Nat) (i : Fin n) (f : Fin n → Nat) :
    tally n (fun k => if k = i then f k else 0) = f i := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    refine Fin.cases ?_ (fun j => ?_) i
    · simp only [tally, if_true, if_neg (Fin.succ_ne_zero _), zeros, Nat.add_zero]
    · have ne : (0 : Fin (n+1)) ≠ j.succ := Ne.symm (Fin.succ_ne_zero j)
      simp only [tally, if_neg ne, Nat.zero_add, Fin.succ_inj]
      exact ih j (fun k => f k.succ)

def fixed {n : Nat} (ticket measured : Fin n) : Nat :=
  if ticket = measured then 1 else 0

theorem one_setting {m n : Nat} (counts : Fin m → Fin n → Nat)
    (i : Fin m) (j : Fin n) :
    tally m (fun x => tally n (fun y => counts x y * fixed x i * fixed y j)) =
    counts i j := by
  have pickRow (x : Fin m) :
      tally n (fun y => counts x y * fixed x i * fixed y j) = counts x j * fixed x i := by
    have h : (fun y => counts x y * fixed x i * fixed y j) =
        (fun y => if y = j then counts x y * fixed x i else 0) := by
      funext y
      unfold fixed
      by_cases a : y = j <;> simp [a]
    rw [h]
    exact pick n j (fun y => counts x y * fixed x i)
  have h : (fun x => tally n (fun y => counts x y * fixed x i * fixed y j)) =
      (fun x => if x = i then counts x j else 0) := by
    funext x
    rw [pickRow x]
    by_cases a : x = i <;> simp [fixed,a]
  rw [h]
  exact pick m i (fun x => counts x j)

#print axioms one_setting
end Mixture
