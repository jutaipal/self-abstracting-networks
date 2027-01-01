import Economy

/-!
The original fifteen-address experiment, without changing its code.
A leaf represents a local constant. The model may select the raw table.
At most two leaves permits the first fork but no nested branch.
-/
namespace NonNested.Previous
open OriginalSplit.Economy

def Affordable (maxLeaves e cap : Nat) : Prop :=
  tableBits ≤ cap ∨ ∃ p, leaves p ≤ maxLeaves ∧
    ∃ m r, Repair (errors p) m r ∧ r ≤ e ∧ bits p m ≤ cap

theorem previous_iff (l e cap : Nat) :
    Affordable l e cap ↔ tableBits ≤ cap ∨
      ∃ k, 1 ≤ k ∧ k ≤ 4 ∧ k ≤ l ∧ floorCost k e ≤ cap := by
  constructor
  · rintro (raw | ⟨p,h,m,r,fix,err,lim⟩)
    · exact .inl raw
    · obtain ⟨lo,hi,pr⟩ := floor_lower p e
      exact .inr ⟨leaves p,lo,hi,h,Nat.le_trans pr
        (Nat.le_trans ((exact_price p e).2 m r fix err) lim)⟩
  · rintro (raw | ⟨k,lo,hi,h,lim⟩)
    · exact .inl raw
    · obtain ⟨size,cost⟩ := floor_attained k e lo hi
      obtain ⟨m,r,fix,err,eq⟩ := (exact_price (representative k) e).1
      exact .inr ⟨representative k,by omega,m,r,fix,err,by omega⟩

/-- Exact zero-error costs. Flat here retains the paid literal side channel
    of the earlier experiment. No literal channel is available in Flat.lean. -/
theorem original_caps (cap : Nat) :
    (Affordable 1 0 cap ↔ 31 ≤ cap) ∧
    (Affordable 2 0 cap ↔ 29 ≤ cap) ∧
    (Affordable 4 0 cap ↔ 27 ≤ cap) := by
  simp only [previous_iff,tableBits]
  refine ⟨⟨?_,?_⟩,⟨?_,?_⟩,⟨?_,?_⟩⟩
  · rintro (raw | ⟨k,lo,hi,h,c⟩)
    · exact raw
    · have eq : k = 1 := by omega
      rw [eq] at c
      exact Nat.le_trans (show 31 ≤ 33 by decide) c
  · exact fun h => .inl h
  · rintro (raw | ⟨k,lo,hi,h,c⟩)
    · omega
    · have bound : k = 1 ∨ k = 2 := by omega
      rcases bound with rfl | rfl
      · exact Nat.le_trans (show 29 ≤ 33 by decide) c
      · exact c
  · exact fun h => .inr ⟨2,by decide,by decide,by decide,h⟩
  · rintro (raw | ⟨k,lo,hi,h,c⟩)
    · omega
    · unfold floorCost at c
      split at c
      · omega
      · split at c <;> omega
  · exact fun h => .inr ⟨3,by decide,by decide,by decide,h⟩

end NonNested.Previous
