import Std

/-!
Optional assumption: every pair of distinct nonempty active sets is nested
or disjoint. Of three regions (intersection, first only, second only) exactly
one is then absent. An observation certifies a set of positive regions.
-/
namespace Laminar
inductive Part where | shared | left | right deriving DecidableEq

/-- The possible absent regions given only positive witnesses. -/
def allows (seen : Part → Prop) (absent : Part) :=
  ∀ t, seen t → t ≠ absent

theorem excludes_others_iff (seen : Part → Prop) (k : Part) :
    (∀ other, allows seen other → other = k) ↔ ∀ t, t ≠ k → seen t := by
  constructor
  · intro unique t diff
    apply Classical.byContradiction
    intro n
    have possible : allows seen t := by
      intro x hx eq
      exact n (eq ▸ hx)
    exact diff (unique t possible)
  · intro h other alt
    apply Classical.byContradiction
    intro ne
    exact alt other (h other ne) rfl

/-- Conservative integer bounds can certify a strict product inequality.
The recovery theorem identifies equality with containment. -/
theorem strict_witness {a b c d A B C D : Nat}
    (ha : A ≤ a) (hb : B ≤ b) (hc : c ≤ C) (hd : d ≤ D)
    (gap : C*D < A*B) : c*d ≠ a*b :=
  Nat.ne_of_lt (Nat.lt_of_le_of_lt (Nat.mul_le_mul hc hd)
    (Nat.lt_of_lt_of_le gap (Nat.mul_le_mul ha hb)))

#print axioms excludes_others_iff
#print axioms strict_witness
end Laminar
