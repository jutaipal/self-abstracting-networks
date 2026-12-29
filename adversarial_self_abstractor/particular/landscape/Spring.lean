/- The balanced scalar example over rationals. The continuous extension,
unbalanced AM-GM argument and stability are discussed in the report. -/
import Std

namespace Landscape

def loss (p l t : Rat) : Rat := p*(2-t^3)^2 + 3*l*t^2

theorem factor (p l t : Rat) :
    loss p l t - loss p l 0 =
      t^2 * (p*(t-1)^2*(t^2+2*t+3)+3*(l-p)) := by
  unfold loss
  grind

theorem stiff (p l t : Rat) (hp : 0 ≤ p) (hl : p ≤ l) :
    loss p l 0 ≤ loss p l t := by
  have h : 0 ≤ (t+1)^2 := Lean.Grind.OrderedRing.sq_nonneg
  have h1 : 0 ≤ t^2+2*t+3 := by grind
  have h2 : 0 ≤ (t-1)^2 := Lean.Grind.OrderedRing.sq_nonneg
  have h3 : 0 ≤ t^2 := Lean.Grind.OrderedRing.sq_nonneg
  have h4 : 0 ≤ p*(t-1)^2 := by exact Rat.mul_nonneg hp h2
  have h5 : 0 ≤ p*(t-1)^2*(t^2+2*t+3) := by exact Rat.mul_nonneg h4 h1
  have h6 : 0 ≤ p*(t-1)^2*(t^2+2*t+3)+3*(l-p) := by grind
  have h7 := Rat.mul_nonneg h3 h6
  have he := factor p l t
  grind

theorem better_iff (p l : Rat) (hp : 0 ≤ p) :
    (∃ t : Rat, loss p l t < loss p l 0) ↔ l < p := by
  constructor
  · rintro ⟨t,h⟩
    by_cases hst : p ≤ l
    · have hb := stiff p l t hp hst
      grind
    · grind
  · intro hl
    refine ⟨1,?_⟩
    unfold loss
    grind

/-- Any nonzero balanced edit satisfying 4*p*t < 3*l hurts at the origin.
For p,l positive this contains a punctured neighbourhood even if l < p. -/
theorem trapped (p l t : Rat) (hp : 0 ≤ p) (ht : t ≠ 0)
    (small : 4*p*t < 3*l) : loss p l 0 < loss p l t := by
  have hs : 0 ≤ (t^2)^2 := Lean.Grind.OrderedRing.sq_nonneg
  have he := Rat.mul_nonneg hp hs
  have hpos : 0 < p*(t^2)^2+3*l-4*p*t := by grind
  have hs2 : 0 < t^2 := by
    by_cases h : 0 < t
    · have h1 := Rat.mul_pos h h
      grind
    · have hn : 0 < -t := by grind
      have h1 := Rat.mul_pos hn hn
      grind
  have h := Rat.mul_pos hs2 hpos
  unfold loss
  grind

end Landscape
