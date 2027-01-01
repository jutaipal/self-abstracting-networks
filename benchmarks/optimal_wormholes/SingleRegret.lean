import SingleController

namespace Wormhole.Nested.Single
open Wormhole.Nested.Stop

def schedule (d : Problem) (p : Price) : Nat → Nat → List Nat
  | 0,_ => []
  | n+1,k => p.work * rate d k :: schedule d p n (k+k)

theorem rising (d : Problem) (p : Price) (n k : Nat) :
    nextAtLeast (p.work * rate d k) (schedule d p n (k+k)) := by
  cases n with
  | zero => trivial
  | succ =>
    simp only [schedule,nextAtLeast,rate,Nat.mul_add]
    omega

theorem schedule_ok (d : Problem) (p : Price) (n k : Nat) :
    increasing (schedule d p n k) := by
  induction n generalizing k with
  | zero => trivial
  | succ n ih => exact ⟨rising _ _ _ _,ih _⟩

/-- Any future loss is at least the current floor plus work already
paid. The hindsight minimum additionally retains the past. -/
theorem hindsight_floor {d p m} (v : Good d p m) (n k : Nat) :
    min m.low (m.base + p.work*m.r.paid) ≤ (drive d p false n k m).low := by
  induction n generalizing k m with
  | zero => exact Nat.min_le_left _ _
  | succ n ih =>
    rw [drive]
    split
    next h =>
      obtain ⟨w,eq,_⟩ := advanced v (Bool.and_eq_true_iff.mp h).1
      apply Nat.le_trans _ (ih w (k+k))
      have lo : (advance d p k m).base ≤ val d p (advance d p k m).r.best :=
        Nat.le_trans w.bound (sound_floor w.valid.ok p)
      have work : p.work*m.r.paid ≤ p.work*(advance d p k m).r.paid :=
        Nat.mul_le_mul_left _ (by omega)
      change min _ _ ≤ min (min m.low (total d p (advance d p k m).r))
        ((advance d p k m).base + p.work*(advance d p k m).r.paid)
      have same : (advance d p k m).base = m.base := rfl
      unfold total
      omega
    · exact Nat.min_le_left _ _

theorem stop_now {d p m k} (v : Good d p m) (h : active d k m = true) (n : Nat) :
    total d p m.r ≤ (drive d p false n (k+k) (advance d p k m)).low +
      stopRisk (debt d p m) (gap d p m) (schedule d p (n+1) k) := by
  obtain ⟨w,eq,_⟩ := advanced v h
  have floor := hindsight_floor w n (k+k)
  have lo : (advance d p k m).base ≤ val d p (advance d p k m).r.best :=
    Nat.le_trans w.bound (sound_floor w.valid.ok p)
  have same : (advance d p k m).base = m.base := rfl
  have low : (advance d p k m).low = min m.low (total d p (advance d p k m).r) := rfl
  rw [low] at floor
  simp only [schedule,stopRisk,debt,gap,total] at floor ⊢
  rw [eq,Nat.mul_add] at floor
  omega

theorem risk_step {d p m k} (v : Good d p m) (h : active d k m = true)
    (yes : willing d p k m = true) (n : Nat) :
    worst (debt d p (advance d p k m)) (gap d p (advance d p k m))
        (schedule d p n (k+k)) ≤
      worst (debt d p m) (gap d p m) (schedule d p (n+1) k) := by
  obtain ⟨_,eq,le⟩ := advanced v h
  have low : (advance d p k m).low = min m.low (total d p (advance d p k m).r) := rfl
  have same : (advance d p k m).base = m.base := rfl
  rw [schedule,purchase yes (rising _ _ _ _)]
  apply monotone
  · unfold debt total
    rw [low]
    unfold total
    rw [eq,Nat.mul_add]
    omega
  · unfold gap
    rw [same]
    omega

/-- The executable's actual regret to the cheapest checkpoint of its
own entire funded traversal, including the option of the raw baseline.
No worst-case behaviour by the observed data is assumed. -/
theorem regret {d p m} (v : Good d p m) (n k : Nat) :
    total d p (drive d p true n k m).r ≤
      (drive d p false n k m).low + worst (debt d p m) (gap d p m) (schedule d p n k) := by
  induction n generalizing m k with
  | zero =>
    change total d p m.r ≤ m.low + debt d p m
    unfold debt
    omega
  | succ n ih =>
    rw [drive,drive]
    cases live : active d k m with
    | false =>
      have ub := unavoidable (debt d p m) (gap d p m) (schedule d p (n+1) k)
      simp only [Bool.false_and,Bool.false_eq_true,↓reduceIte]
      unfold debt at ub ⊢
      omega
    | true =>
      cases go : willing d p k m with
      | false =>
        simp only [Bool.not_true,Bool.not_false,Bool.false_or,Bool.true_or,
          Bool.true_and,Bool.false_eq_true,↓reduceIte]
        rw [schedule,decline go]
        exact stop_now v live n
      | true =>
        simp only [Bool.not_true,Bool.not_false,Bool.false_or,Bool.true_or,Bool.true_and,↓reduceIte]
        exact Nat.le_trans (ih (advanced v live).1 (k+k))
          (Nat.add_le_add_left (risk_step v live go n) _)

end Wormhole.Nested.Single
