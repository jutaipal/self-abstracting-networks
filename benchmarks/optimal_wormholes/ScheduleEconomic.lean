import ScheduleLive

/-! An independent objective. Compare paid loss to a fixed, ideal observer
who can stop at every atomic probe, with no planning fees. -/
namespace Wormhole.Nested.Checkpoint.Economic

/-- v is the model and deployment loss before search. F is its lower
bound. All values here are in the same scaled price units. -/
def Envelope (v F N : Nat) (x : Nat → Nat) :=
  x 0 = v ∧ (∀ i, i ≤ N → F ≤ x i) ∧
  ∀ i j, i ≤ j → j ≤ N → x j ≤ x i

/-- A deterministic procedure may decide its next checkpoint after
seeing all the prefix data, and pay arbitrary extra planning fees.
Nonanticipation is expressed by the common no-return path. -/
def Procedure (v F N unit fee : Nat) (allFit : Bool)
    (loss : (Nat → Nat) → Nat) :=
  ∃ k bill, k ≤ N ∧ (k = N → 0 < N → allFit = true) ∧
    (k = N → 0 < N → fee ≤ bill) ∧
    ∀ x, Envelope v F N x → (∀ i, i ≤ k → x i = v) →
      loss x = v + unit*k + bill

def Protect (v F N unit r : Nat) (loss : (Nat → Nat) → Nat) :=
  ∀ x, Envelope v F N x → ∀ t, t ≤ N → loss x ≤ x t + unit*t + r

def declineCost (v F N unit : Nat) := if N = 0 then 0 else v - (F+unit)

def guarantee (v F N unit fee : Nat) (allFit : Bool) :=
  if allFit then min (declineCost v F N unit) (unit*N+fee)
  else declineCost v F N unit

def finishAll (v F N unit fee : Nat) (allFit : Bool) :=
  allFit && decide (unit*N+fee < declineCost v F N unit)

def rule (v F N unit fee : Nat) (allFit : Bool) (x : Nat → Nat) :=
  if finishAll v F N unit fee allFit then x N + unit*N + fee else v

theorem lower_bound {v F N unit fee r allFit loss} (lo : F ≤ v)
    (proc : Procedure v F N unit fee allFit loss)
    (bound : Protect v F N unit r loss) :
    guarantee v F N unit fee allFit ≤ r := by
  obtain ⟨k,bill,le,able,paid,common⟩ := proc
  unfold guarantee declineCost
  by_cases hz : N = 0
  · simp [hz]
  rw [if_neg hz]
  by_cases endpt : k = N
  · have flat : Envelope v F N (fun _ => v) :=
      ⟨rfl,fun _ _ => lo,fun _ _ _ _ => Nat.le_refl _⟩
    have h := bound _ flat 0 (Nat.zero_le _)
    rw [common _ flat (by simp),Nat.mul_zero,endpt] at h
    rw [if_pos (able endpt (by omega))]
    have hf := paid endpt (by omega)
    omega
  · let x := fun i => if i ≤ k then v else F
    have good : Envelope v F N x := by
      refine ⟨by simp [x],?_,?_⟩
      · intro i _
        unfold x
        split <;> omega
      · intro i j ij _
        unfold x
        split <;> split <;> omega
    have nxt : x (k+1) = F := by simp [x]; omega
    have h := bound x good (k+1) (by omega)
    rw [common x good (by intro i hi; simp [x,hi]),nxt,Nat.mul_add,Nat.mul_one] at h
    split <;> omega

theorem feasible (v F N unit fee : Nat) (allFit : Bool) :
    Procedure v F N unit fee allFit (rule v F N unit fee allFit) := by
  unfold rule
  by_cases h : finishAll v F N unit fee allFit = true
  · refine ⟨N,fee,Nat.le_refl _,fun _ _ => (Bool.and_eq_true_iff.mp h).1,
      fun _ _ => Nat.le_refl _,?_⟩
    intro x _ flat
    simp [h,flat N (Nat.le_refl _)]
  · refine ⟨0,0,Nat.zero_le _,by intros; omega,by intros; omega,?_⟩
    intro x _ _
    simp [h]

theorem achieved (v F N unit fee : Nat) (allFit : Bool) :
    Protect v F N unit (guarantee v F N unit fee allFit) (rule v F N unit fee allFit) := by
  intro x good t ht
  unfold rule guarantee
  split
  next yes =>
    obtain ⟨room,lt⟩ := Bool.and_eq_true_iff.mp yes
    rw [if_pos room,Nat.min_eq_right (Nat.le_of_lt (of_decide_eq_true lt))]
    have le := good.2.2 t N ht (Nat.le_refl _)
    omega
  next no =>
    have eq : (if allFit then min (declineCost v F N unit) (unit*N+fee)
        else declineCost v F N unit) = declineCost v F N unit := by
      split
      next yes =>
        have h := fun lt => no (Bool.and_eq_true_iff.mpr ⟨yes,decide_eq_true lt⟩)
        exact Nat.min_eq_left (Nat.le_of_not_gt h)
      · rfl
    rw [eq]
    cases t with
    | zero => rw [good.1]; omega
    | succ t =>
      have le := good.2.1 _ ht
      rw [Nat.mul_add,Nat.mul_one]
      unfold declineCost
      rw [if_neg (by omega)]
      omega

/-- Tight over every procedure satisfying the no-return-path constraint,
including adaptive strategies. Ties select immediate literal output. -/
theorem minimax {v F N unit fee r allFit} (lo : F ≤ v) :
    (∃ loss, Procedure v F N unit fee allFit loss ∧ Protect v F N unit r loss) ↔
      guarantee v F N unit fee allFit ≤ r := by
  constructor
  · rintro ⟨loss,proc,ok⟩
    exact lower_bound lo proc ok
  · intro h
    refine ⟨_,feasible ..,?_⟩
    intro x ok t ht
    exact Nat.le_trans (achieved v F N unit fee allFit x ok t ht) (Nat.add_le_add_left h _)

/-- At a fixed endpoint, adding intermediate checkpoints cannot improve
the model in a traversal independent of the check times. -/
theorem merge_checks (value setup unit : Nat) {xs : Plan} (nonempty : 0 < xs.length) :
    value + (setup+2*xs.sum+1)*unit ≤ value + (setup+2*xs.sum+xs.length)*unit :=
  Nat.add_le_add_left (Nat.mul_le_mul_right _ (Nat.add_le_add_left nonempty _)) _

end Wormhole.Nested.Checkpoint.Economic
