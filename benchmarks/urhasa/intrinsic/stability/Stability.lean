import Std
namespace Stability
-- Integer multiplicities describe arbitrary rational mixtures after normalising.
-- Each element is the code length on a whole, equal-size calibration block.
def cost : List Nat → Nat
  | [] => 0
  | x::xs => x + cost xs

theorem upper (xs : List Nat) (m : Nat) (h : ∀ x ∈ xs, x ≤ m) :
    cost xs ≤ xs.length*m := by
  induction xs with
  | nil => simp [cost]
  | cons a xs ih =>
    have ha := h a (by simp)
    have ht := ih (fun x hx => h x (by simp [hx]))
    simp only [cost,List.length_cons,Nat.succ_mul]
    omega

theorem concentrated (n m : Nat) : cost (List.replicate n m) = n*m := by
  induction n with
  | zero => simp [cost]
  | succ n ih =>
    rw [List.replicate_succ,cost,ih,Nat.succ_mul,Nat.add_comm]

def premium (xs : List Nat) (m : Nat) := xs.length*m - cost xs

theorem least (xs : List Nat) (m p : Nat) (hm : m ∈ xs)
    (h : ∀ x ∈ xs, x ≤ m) :
    (∀ ys : List Nat, ys.length = xs.length → (∀ y ∈ ys, y ∈ xs) →
      cost ys ≤ cost xs + p) ↔ premium xs m ≤ p := by
  unfold premium
  constructor
  · intro all
    have a := all (List.replicate xs.length m) (by simp) (by
      intro y hy
      have eq : y = m := (List.mem_replicate.mp hy).2
      exact eq.symm ▸ hm)
    rw [concentrated] at a
    omega
  · intro hp ys len sub
    have b := upper ys m (fun y hy => h y (sub y hy))
    rw [len] at b
    omega

theorem exactPrice (xs : List Nat) (m : Nat) (h : ∀ x ∈ xs, x ≤ m) :
    cost xs + premium xs m = xs.length*m := by
  have := upper xs m h
  unfold premium
  omega

theorem errorCap (xs : List Nat) (cap : Nat) :
    (∀ ys : List Nat, (∀ y ∈ ys, y ∈ xs) → cost ys ≤ ys.length*cap) ↔
    ∀ x ∈ xs, x ≤ cap := by
  constructor
  · intro h x hx
    have := h [x] (by simp [hx])
    simpa [cost] using this
  · intro h ys sub
    exact upper ys cap (fun y hy => h y (sub y hy))

theorem unrestricted (estimate : List Nat → Nat) (xs : List Nat) :
    ∃ future : Nat, estimate xs < future := ⟨_,Nat.lt_succ_self _⟩
end Stability

namespace Stability
theorem shiftCost (xs : List Nat) (c : Nat) :
    cost (xs.map (fun x => x+c)) = cost xs + xs.length*c := by
  induction xs with
  | nil => simp [cost]
  | cons x xs ih =>
    simp only [List.map, cost, List.length_cons, Nat.succ_mul, ih]
    omega

-- Nonnegative offsets let us use least on signed differences to a fixed reference.
theorem offsetInvariant (xs : List Nat) (m c : Nat) :
    premium (xs.map (fun x => x+c)) (m+c) = premium xs m := by
  unfold premium
  rw [List.length_map, shiftCost, Nat.mul_add]
  omega
end Stability
