import Std

namespace Wormhole.Layer1

/-- Squared loss saved by a common additive correction on an entire
integer-valued block. Positive means the corrected block is better. -/
def gain (p : Int) : List Int → Int
  | [] => 0
  | x :: xs => (x*x - (x-p)*(x-p)) + gain p xs

theorem common_gain (p : Int) (xs : List Int) :
    gain p xs = xs.sum*p + xs.sum*p - (xs.length : Int)*(p*p) := by
  induction xs with
  | nil => simp [gain]
  | cons x xs ih =>
    simp only [gain,ih,List.sum_cons,List.length_cons,Int.ofNat_add,
      Int.ofNat_one,Int.sub_mul,Int.mul_sub,Int.add_mul,Int.one_mul,Int.mul_comm p x]
    omega

theorem sufficient_for_offset {xs ys : List Int}
    (s : xs.sum = ys.sum) (n : xs.length = ys.length) (p : Int) :
    gain p xs = gain p ys := by
  rw [common_gain,common_gain,s,n]

/-- The same sum decides between constant offsets, but need not
control a single large error. -/
theorem maximum_can_differ :
    (∀ p, gain p [1,-1] = gain p [3,-3]) ∧
    (∀ x ∈ ([1,-1] : List Int), -1 ≤ x ∧ x ≤ 1) ∧
    (∃ x ∈ ([3,-3] : List Int), 1 < x) := by
  constructor
  · intro p
    apply sufficient_for_offset (xs := [1,-1]) (ys := [3,-3])
    · decide
    · rfl
  constructor
  · intro x h
    simp only [List.mem_cons,List.not_mem_nil,or_false] at h
    omega
  · exact ⟨3,by simp,by decide⟩

/-- Work in the whitened coordinates of an ellipsoid. A global
radius discards the distribution of energy among groups. -/
def energy (a b : Nat) := a*a + b*b

theorem radial_blind (f : Nat → Nat) :
    f (energy 3 4) ≠ 9 ∨ f (energy 0 5) ≠ 0 := by
  change f 25 ≠ 9 ∨ f 25 ≠ 0
  omega

/-- A two-bin frequency contrast distinguishes two orders of
the same values even given the largest absolute deviation. -/
theorem order_blind :
    ([1,1,-1,-1] : List Int).sum = ([1,-1,1,-1] : List Int).sum ∧
    ([1,1,-1,-1] : List Int).map Int.natAbs = ([1,-1,1,-1] : List Int).map Int.natAbs ∧
    (1-1+(-1)-(-1) : Int) ≠ 1-(-1)+1-(-1) := by decide

end Wormhole.Layer1

#print axioms Wormhole.Layer1.common_gain
#print axioms Wormhole.Layer1.sufficient_for_offset
#print axioms Wormhole.Layer1.maximum_can_differ
#print axioms Wormhole.Layer1.radial_blind
#print axioms Wormhole.Layer1.order_blind
