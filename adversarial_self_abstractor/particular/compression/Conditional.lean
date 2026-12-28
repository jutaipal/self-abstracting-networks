/-
How far must a better model be? Work relative to a specified residual
decoder, on a fixed dataset, with fixed public information. We need no
oracle for Kolmogorov complexity. The hypotheses below are obligations.
-/
import CertifiedSearch

namespace CompressionSearch

variable {α : Type}

/-- 'accepts a w' says decoding w with a available reconstructs the data.
'regret a' bounds the excess of the chosen residual code over any valid
alternative given a. A patch plus the new residual has to be serializable
for that SAME decoder. 'overhead' includes any framing or interpreter. -/
structure Transfer (d : Cap α) (r regret : α → Nat) (overhead : Nat) where
  accepts : α → List Bool → Prop
  direct : ∀ a, ∃ w, accepts a w ∧ w.length = r a
  efficient : ∀ a w, accepts a w → r a ≤ w.length + regret a
  translate : ∀ a b w, accepts b w →
    ∃ u, accepts a u ∧ u.length ≤ d.d a b + overhead + w.length

variable {d : Cap α} {r regret : α → Nat} {overhead : Nat}

theorem Transfer.bound (T : Transfer d r regret overhead) (a b : α) :
    r a ≤ r b + d.d a b + overhead + regret a := by
  obtain ⟨w, hw, len⟩ := T.direct b
  obtain ⟨u, hu, le⟩ := T.translate a b w hw
  have h := T.efficient a u hu
  omega

/-- If the replacement costs c more model bits yet saves at least g bits
overall, the description of the change must cover BOTH, up to the old
coder's regret and framing cost. -/
theorem Transfer.distance_needed (T : Transfer d r regret overhead)
    (m : α → Nat) (a b : α) (c g : Nat)
    (price : m b = m a + c) (saves : total m r b + g ≤ total m r a) :
    c + g ≤ d.d a b + overhead + regret a := by
  have h := T.bound a b
  unfold total at saves
  omega

/-- Add source-specific slack while preserving the triangle inequality
and a zero diagonal. No decision procedure is needed for the decoder. -/
def Cap.withSlack [DecidableEq α] (d : Cap α) (s : α → Nat) : Cap α where
  d a b := if a = b then 0 else d.d a b + s a
  self := by simp
  tri a b c := by
    by_cases ab : a = b
    · subst b; simp
    by_cases bc : b = c
    · subst c; simp
    have t := d.tri a b c
    simp only [ab, bc, ite_false]
    split <;> omega

/-- This plugs directly into search_correct. Merely specifying a distance
without supplying a transfer argument gives no such guarantee. -/
theorem Transfer.sound [DecidableEq α] (T : Transfer d r regret overhead) :
    Respects (d.withSlack (fun a => overhead + regret a)) r := by
  intro a b
  have h := T.bound a b
  simp only [Cap.withSlack]
  split
  · rename_i e
    simp [e]
  · omega

end CompressionSearch
