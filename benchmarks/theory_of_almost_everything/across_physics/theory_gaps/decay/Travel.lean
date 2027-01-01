import Std

/-! A freely aligned sequence need not explain any of the observed bits. -/
namespace Travel

/-- A known, periodic sequence. -/
def tape (n : Nat) : Bool := decide (n % 2 = 1)

/-- Advance one place to switch bit, two places to repeat it.
This construction uses the new answer and therefore cannot forecast it. -/
def position (s : Nat → Bool) : Nat → Nat
  | 0 => if s 0 then 1 else 0
  | n+1 => position s n + if s n = s (n+1) then 2 else 1

theorem speed (s : Nat → Bool) (n : Nat) :
    position s (n+1) = position s n + 1 ∨ position s (n+1) = position s n + 2 := by
  rw [position]
  split <;> simp

theorem tracking (s : Nat → Bool) (n : Nat) : tape (position s n) = s n := by
  induction n with
  | zero => cases h : s 0 <;> simp [position,tape,h]
  | succ n ih =>
    rw [position]
    cases a : s n <;> cases b : s (n+1) <;> simp [tape,a,b] at ih ⊢ <;> omega

theorem arbitrary (s : Nat → Bool) : ∃ x : Nat → Nat,
    x 0 ≤ 1 ∧ (∀ n, x (n+1) = x n + 1 ∨ x (n+1) = x n + 2) ∧
    ∀ n, tape (x n) = s n := by
  exact ⟨position s, by rw [position]; split <;> decide, speed s, tracking s⟩

/-- Two records with the same path agree at every point. The alignment
therefore carries all information needed to reconstruct the record. -/
theorem injective {s t : Nat → Bool} (e : position s = position t) : s = t := by
  funext n
  rw [← tracking s n, ← tracking t n,e]

#print axioms speed
#print axioms tracking
#print axioms arbitrary
#print axioms injective
end Travel
