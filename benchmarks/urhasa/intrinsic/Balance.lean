import Std
namespace BalancedLayer
-- Costs include any definitions and references required by each decoder.
def joint (m g : Nat) := 1 + min m g

theorem exchange (m g : Nat) : joint m g = joint g m := by
  unfold joint
  rw [Nat.min_comm]

-- A macro of total definition cost d used k times, whose expanded graph
-- costs c + saving per call. Costs common to both sides cancel.
theorem breakEven (base d k c saving : Nat) :
    base + d + k*c < base + k*(c+saving) ↔ d < k*saving := by
  rw [Nat.mul_add]
  omega

-- If all expressions can change notation and their respective total
-- lengths swap, constrained rankings are invariant. This includes ties.
def wins (e B : Nat) (err work m g other : Nat → Nat) (i : Nat) :=
  err i ≤ e ∧ work i ≤ B ∧
  ∀ j, err j ≤ e → work j ≤ B →
    other i + joint (m i) (g i) ≤ other j + joint (m j) (g j)

theorem invariant (e B : Nat) (err work m g other : Nat → Nat) (i : Nat) :
    wins e B err work m g other i ↔ wins e B err work g m other i := by
  unfold wins joint
  simp only [Nat.min_comm]
end BalancedLayer
