import Std
namespace Drift
def variation (a b : Int) := max (a-b) (b-a)

-- Worst two-block signed excess, relative to the observed pair.
theorem lossOfBenefit (a b : Int) :
    a + b + variation a b = 2 * max a b := by
  unfold variation
  omega

theorem sharp (a b c d p : Int) :
    variation a b + variation c d ≤ p ↔
    ∀ x y : Int, (x=a ∨ x=b) → (y=c ∨ y=d) →
      2*x+2*y ≤ a+b+c+d+p := by
  unfold variation
  constructor
  · intro h x y hx hy
    omega
  · intro h
    have aa := h a c (.inl rfl) (.inl rfl)
    have ab := h a d (.inl rfl) (.inr rfl)
    have ba := h b c (.inr rfl) (.inl rfl)
    have bb := h b d (.inr rfl) (.inr rfl)
    omega

theorem invariant (a b c : Int) : variation (a+c) (b+c) = variation a b := by
  unfold variation
  omega

theorem canMiss (a b : Int) (h : a < b) (g : b < 0) :
    max 0 (max a b) = 0 ∧ 0 < variation a b := by
  unfold variation
  omega
end Drift
