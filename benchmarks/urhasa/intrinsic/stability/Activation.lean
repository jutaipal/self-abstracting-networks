import Std
namespace Activation
-- Budget includes search, evaluation and predicate cost. Error is total
-- squared loss in fixed units. All four regions use a common partition.
structure OptionCost where
  bits : Nat
  work : Nat
  loss : Nat

def ok (x : OptionCost) (B E : Nat) := x.work ≤ B ∧ x.loss ≤ E

def wins (x y : OptionCost) (B E : Nat) :=
  ok x B E ∧ (ok y B E → x.bits < y.bits)

-- u,v encode active residuals on the two regions. s,t encode muted ones.
-- k is common overhead. m,g,d encode the respective program descriptions.
-- Conditional program activates on region one only.
theorem selectGate (k u v s t m g d wg wa wd eg ea ed B E : Nat) :
    let gated : OptionCost := ⟨k + g + u + t, wg, eg⟩
    let active : OptionCost := ⟨k + m + u + v, wa, ea⟩
    let muted : OptionCost := ⟨k + d + s + t, wd, ed⟩
    (wins gated active B E ∧ wins gated muted B E) ↔
     wg ≤ B ∧ eg ≤ E ∧
     (wa ≤ B → ea ≤ E → g + t < m + v) ∧
     (wd ≤ B → ed ≤ E → g + u < d + s) := by
  simp only [wins,ok]
  omega

-- Shared residual codec or changed Rice parameter: use whole-program totals.
theorem fullScore (base extra old new : Nat) :
    base + extra + new < base + old ↔ extra + new < old := by omega

-- If the native winner survives the smaller search, any newly adopted
-- gated alternative must strictly improve its code under native tie-breaking.
theorem opportunity (old anchor new fee : Nat) (h : old ≤ anchor) :
    new + fee < old ↔ new + fee + (anchor - old) < anchor := by omega

-- Gate labels are complementary. Searching both orientations costs one bit.
theorem orientation (u v s t : Nat) :
    min (u+t) (s+v) ≤ u+t ∧ min (u+t) (s+v) ≤ s+v := by omega
end Activation
