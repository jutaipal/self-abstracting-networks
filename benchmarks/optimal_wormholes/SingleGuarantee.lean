import SingleRegret

namespace Wormhole.Nested.Single
open Wormhole.Nested.Stop

def coarseGap (d : Problem) (p : Price) := literalValue d p - floorCost d p 0

theorem start_increasing (d : Problem) (p : Price) (s : Bool) (n : Nat) :
    nextAtLeast (p.work * startCost d s) (schedule d p n (first d + first d)) := by
  cases n with
  | zero => trivial
  | succ n =>
    simp only [schedule,nextAtLeast]
    apply Nat.mul_le_mul_left
    have f : fee d s ≤ first d := by cases s <;> simp [fee,first]
    simp only [startCost,rate,tick,Nat.mul_add,Nat.add_mul]
    omega

theorem before (d : Problem) (p : Price) (s : Bool) :
    total d p (bootstrap d p s).r = total d p (init d) + p.work * fee d s ∧
    debt d p (bootstrap d p s) = p.work * fee d s ∧
    gap d p (bootstrap d p s) ≤ coarseGap d p := by
  have e : total d p (bootstrap d p s).r = total d p (init d) + p.work * fee d s := by
    simp only [bootstrap,total,prepay,Nat.mul_add,Nat.add_assoc]
  refine ⟨e,?_,?_⟩
  · unfold debt
    rw [e]
    exact Nat.add_sub_cancel_left _ _
  · unfold gap coarseGap
    rw [← initial_price d p]
    apply Nat.sub_le_sub_left
    simp only [bootstrap]
    split
    · exact floor_refines _ _
    · exact Nat.le_refl _

def allowance (d : Problem) (p : Price) (s : Bool) :=
  if decide (room d s) then
    worst 0 (coarseGap d p) (p.work * startCost d s ::
      schedule d p (d.budget-1) (first d + first d))
  else 0

theorem entry_risk {d : Problem} {p : Price} {s : Bool} (cash : room d s) (n : Nat) :
    let a := bootstrap d p s
    let r := worst 0 (coarseGap d p) (p.work * startCost d s ::
      schedule d p n (first d + first d))
    total d p (if enter d p s then drive d p true (n+1) (first d) a else plain d p).r ≤
      (drive d p false (n+1) (first d) a).low + r := by
  have v := begin_ok (d:=d) p s (by unfold room startCost at cash; omega)
  obtain ⟨price,dep,le⟩ := before d p s
  dsimp only
  cases h : enter d p s with
  | true =>
    simp only [↓reduceIte]
    apply Nat.le_trans (regret v (n+1) (first d))
    apply Nat.add_le_add_left
    rw [dep,schedule]
    have inc := start_increasing d p s n
    change buy 0 (coarseGap d p) (p.work * startCost d s) = true at h
    simp only [startCost,Nat.mul_add] at h inc ⊢
    exact scan_risk le h inc
  | false =>
    have ready : active d (first d) (bootstrap d p s) = true := by
      simp [active,bootstrap,prepay,init,funded,deploy,lit]
      unfold room startCost at cash
      omega
    have bound := stop_now v ready n
    rw [price,dep,schedule,stopRisk] at bound
    have raw : total d p (plain d p).r = total d p (init d) := by
      simpa [plain,fee] using (before d p false).1
    change buy 0 (coarseGap d p) (p.work * startCost d s) = false at h
    rw [decline h,stopRisk]
    simp only [Bool.false_eq_true,↓reduceIte,raw]
    rw [drive]
    simp only [ready,Bool.not_false,Bool.true_or,Bool.true_and,↓reduceIte,startCost,Nat.mul_add]
    omega

/-- The post-scan risk includes the initial learning charge even when no
subsequent probe is purchased. The hindsight comparator can skip the scan
altogether by stopping at the literal program. -/
theorem single_problem (d : Problem) (p : Price) (s : Bool) :
    total d p (solveOne d p s true).r ≤ (solveOne d p s false).low + allowance d p s := by
  by_cases cash : room d s
  · have positive : 0 < d.budget := by
      unfold room startCost rate at cash
      omega
    have e : d.budget - 1 + 1 = d.budget := by omega
    have b := entry_risk (p:=p) cash (d.budget-1)
    rw [e] at b
    simpa [solveOne,allowance,cash] using b
  · simp [solveOne,allowance,cash,plain,bootstrap,prepay,fee,total]

end Wormhole.Nested.Single
