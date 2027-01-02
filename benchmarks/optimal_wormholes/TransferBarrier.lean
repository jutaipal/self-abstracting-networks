import Std

namespace TransferBarrier

/-- Upper bounds on later error use the same integer scale as the cap.
  The uncertainty is an external assumption. -/
def Reliable (observed radius cap : Nat) : Prop :=
  ∀ future : Nat, future ≤ observed + radius → future ≤ cap

theorem robust_cap (observed radius cap : Nat) :
    Reliable observed radius cap ↔ observed + radius ≤ cap := by
  constructor
  · intro h
    exact h _ (Nat.le_refl _)
  · intro h future bound
    exact Nat.le_trans bound h

/-- With a fixed fitted parent, the smaller program is admissible exactly
  when its work fits and its entire uncertainty interval meets the limit. -/
theorem paid_keep (observed radius cap spent run B : Nat) (h : spent ≤ B) :
    (spent + run ≤ B ∧ Reliable observed radius cap) ↔
    (run ≤ B - spent ∧ observed + radius ≤ cap) := by
  rw [robust_cap]
  omega

/-- Same available screen, two possible futures. In one future the extra
  primitive is indispensable. In the other it is harmful. -/
def futureError (world keep : Bool) : Nat := if world = keep then 0 else 2

theorem each_world_solvable (world : Bool) :
    ∃ keep, futureError world keep ≤ 1 := by
  exact ⟨world, by simp [futureError]⟩

theorem no_universal_rule (decideKeep : Nat → Bool) (screen : Nat) :
    ∃ world, 1 < futureError world (decideKeep screen) := by
  cases h : decideKeep screen with
  | false => exact ⟨true, by decide⟩
  | true => exact ⟨false, by decide⟩

/-- Nonnegative work means a hindsight oracle that knows the winning
  parent never needs to buy a different parent on the way to it. -/
theorem omit_sibling (raw other source dispatch B : Nat)
    (feasible : raw + other + source + dispatch ≤ B) :
    raw + source + dispatch ≤ B := by omega

end TransferBarrier

#print axioms TransferBarrier.robust_cap
#print axioms TransferBarrier.paid_keep
#print axioms TransferBarrier.each_world_solvable
#print axioms TransferBarrier.no_universal_rule
#print axioms TransferBarrier.omit_sibling
