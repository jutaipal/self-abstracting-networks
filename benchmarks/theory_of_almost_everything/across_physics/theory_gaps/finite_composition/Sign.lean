import Std

namespace SignTest

/-- Phase sensitivity for two finite alternatives. Negation is the only
    "phase" used. No observation rule is built into this equivalence. -/
def erases (detector : Int → Int → Int) :=
  ∀ a b, detector a b = detector a (-b)

theorem insensitive_iff (detector : Int → Int → Int) :
    erases detector ↔
      ∃ g : Int → Nat → Int, ∀ a b, detector a b = g a b.natAbs := by
  constructor
  · intro h
    refine ⟨fun a n => detector a n,?_⟩
    intro a b
    cases b with
    | ofNat n => rfl
    | negSucc n => exact h a (Int.negSucc n)
  · rintro ⟨g,hg⟩ a b
    rw [hg a b, hg a (-b), Int.natAbs_neg]

/-- Adding two intensities is insensitive even with arbitrary background. -/
theorem intensity (floor : Int) : erases (fun a b => floor + a*a + b*b) := by
  intro a b
  simp

/-- A nonlinear classical sensor after addition also gives a cross term.
    Both readings (9 and 1 before background) are strictly positive. -/
theorem after_sum (floor : Int) :
    (floor+(2+1)*(2+1)) - (floor+(2+(-1))*(2+(-1))) = 8 := by omega

/-- An additive two-path response cannot exhibit a nonzero cross contrast.
    This equation is about the complete readout, including the instrument. -/
theorem additive_iff (d l r both : Int) :
    both + d = l + r ↔
    ∃ base a b : Int, d = base ∧ l = base+a ∧ r = base+b ∧ both = base+a+b := by
  constructor
  · intro eq
    exact ⟨d,l-d,r-d,by omega⟩
  · rintro ⟨base,a,b,h⟩
    omega

#print axioms insensitive_iff
#print axioms intensity
#print axioms after_sum
#print axioms additive_iff
end SignTest
