import Information
import Minimum

namespace Carrier
open Arch

/-- Only compare withdrawals to a reserve. One bit per probe.
    The graph bit can be ambiguous on the two split placements. -/
def classify (site first second : Bool) : Arch :=
  if first then
    if second then (if site then gg else core) else gp
  else
    if second then pg else pp

theorem threshold (a : Arch) (y : Fin 3 → Int) (fit : fits 3 1 three a y) :
    classify (decide (3 ≤ y 0)) (decide (3 ≤ y 1)) (decide (3 ≤ y 2)) = group a := by
  have h (i : Fin 3) := (interval _ 1 _ (by decide)).mp (fit i)
  have hs := h 0
  have hx := h 1
  have hy := h 2
  cases a <;>
    simp [three,debit,gCount,link,group,classify] at hs hx hy ⊢ <;>
    split <;> simp_all <;> first | omega | (split <;> simp_all <;> omega)

/-- Even if binary questions are adaptive, each realized transcript
    can be padded to the worst-case depth. Choose one possible transcript
    per class. All five must be different. -/
theorem binary_lower (depth : Nat) (one : Fin 5 → Fin (2^depth))
    (decode : Fin (2^depth) → Fin 5) (correct : ∀ i, decode (one i) = i) :
    3 ≤ depth := by
  have h : 5 ≤ 2^depth := CarrierInfo.inject_bound one (by
    intro i j same
    rw [← correct i,← correct j,same])
  apply Nat.le_of_not_lt
  intro tooSmall
  have bound : 2^depth ≤ 2^2 := Nat.pow_le_pow_right (by decide) (by omega)
  omega

#print axioms threshold
#print axioms binary_lower
end Carrier
