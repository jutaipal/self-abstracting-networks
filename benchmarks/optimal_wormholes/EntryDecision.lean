import EntryChoice

namespace Wormhole.Nested.Entry
open Wormhole.Synthesis Wormhole.Nested.Stop Wormhole.Nested.Single

/-- To protect the paid incumbent itself, a guaranteed reduction has to
cover the next bill. When zero improvement is possible this permits only
zero-priced blocks. A separate certificate could raise the lower bound. -/
theorem preserve_iff {lo hi : Nat} (le : lo ≤ hi) (bill : Nat) :
    (∀ x, lo ≤ x → x ≤ hi → bill ≤ x) ↔ bill ≤ lo := by
  exact ⟨fun h => h lo (Nat.le_refl _) le, fun h _ lb _ => Nat.le_trans h lb⟩

theorem zero_only (d : Problem) (p : Price) (k g : Nat) :
    (∀ x, x ≤ g → p.work*rate d k ≤ x) ↔ p.work = 0 := by
  constructor
  · intro h
    have z := h 0 (Nat.zero_le _)
    unfold rate at z
    rw [Nat.mul_add,Nat.mul_one] at z
    omega
  · intro z x _
    simp [z]

abbrev fitsPass (d : Problem) := d.data.length + feeFor d + reserve d ≤ d.budget

def declined (d : Problem) (p : Price) : Meter :=
  {r := prepay (init d) 1, base := floorCost d p 0, low := baseline d p, setup := 1}

/-- If no full assessment fits there is no decision. Otherwise pay one
unit either way. At zero work price the bounded traversal can only help. -/
def choose (d : Problem) (p : Price) : Meter :=
  if decide (fitsPass d) then
    if p.work = 0 then runJob d p .guarded
    else if takePass d p then seed d p else declined d p
  else plain d p

theorem pass_admitted {d p} (cash : fitsPass d) (go : takePass d p = true) :
    admitted d p = true := by
  have le : p.work ≤ p.work * feeFor d := by
    rw [feeFor,Nat.mul_add,Nat.mul_one]
    omega
  have mx := Nat.mul_le_mul_left d.data.length
    (Nat.sub_le (rawPrice d p) (cheapest d p))
  rw [Nat.mul_comm d.data.length (rawPrice d p)] at mx
  have eq : floorCost d p 0 + rawPrice d p * d.data.length = literalValue d p := by
    unfold floorCost rawPrice literalValue
    simp only [Nat.mul_zero,Nat.add_zero,Nat.mul_add,Nat.add_mul,Nat.mul_assoc]
    omega
  simp only [takePass,decide_eq_true_eq,potential] at go
  exact Bool.and_eq_true_iff.mpr ⟨decide_eq_true cash,decide_eq_true (by omega)⟩

theorem declined_cost (d : Problem) (p : Price) :
    total d p (declined d p).r = baseline d p + p.work := by
  simp only [declined,prepay,baseline,total,Nat.mul_add,Nat.mul_one,Nat.add_assoc]

theorem choice_safe {d : Problem} (p : Price)
    (budget : d.data.length + d.data.length ≤ d.budget) : Good d p (choose d p) := by
  unfold choose
  split
  next h =>
    have cash : fitsPass d := of_decide_eq_true h
    split
    · exact safe p .guarded budget
    split
    next go => exact seeded (pass_admitted cash go)
    · refine ⟨paid_valid (raw_valid p budget) ?_,floor_refines _ _,?_,?_,Nat.le_refl _⟩
      · simp only [init,deploy,lit,List.length_nil,Nat.mul_zero,Nat.add_zero]
        unfold fitsPass reserve feeFor at cash
        omega
      · change baseline d p ≤ total d p (declined d p).r
        rw [declined_cost]
        omega
      · simp [declined,prepay,init]
  · exact begin_ok p false (by simpa [fee] using budget)

theorem choice_regret {d : Problem} {p : Price} (cash : fitsPass d) (pos : 0 < p.work) :
    total d p (choose d p).r - min (baseline d p) (total d p (seed d p).r) =
      riskAt (p.work*feeFor d) p.work (saving d p d.data) (takePass d p) := by
  have a := actual_saving d p
  have b : baseline d p = literalValue d p + p.work*d.data.length := by
    unfold baseline total
    rw [initial_price]
    rfl
  have bound : saving d p d.data ≤ baseline d p := by omega
  have paid : total d p (seed d p).r = baseline d p - saving d p d.data + p.work*feeFor d := by
    simp only [seed,total,exact_price,Nat.mul_add]
    omega
  have h := regret_exact (fee:=p.work*feeFor d) (decision:=p.work) bound (takePass d p)
  rw [choose,if_pos (decide_eq_true cash),if_neg (Nat.ne_of_gt pos),← h]
  split <;> simp only [paid,declined_cost]

theorem focus_choice {i e : Nat} (hi : i < 81) (he : e ∈ [0,1]) :
    let d := job i e 2048
    total d half (choose d half).r < baseline d half ↔ ¬(i = 80 ∧ e = 0) := by
  have go : takePass (job i e 2048) half = true := by rfl
  have cash : fitsPass (job i e 2048) := by exact Nat.le_of_ble_eq_true rfl
  dsimp only
  rw [choose,if_pos (decide_eq_true cash),if_neg (by decide : half.work ≠ 0),
    if_pos go,seed_win]
  have h := focus_exact hi he
  dsimp only at h
  rw [wins_iff,pass_admitted cash go] at h
  simpa using h

end Wormhole.Nested.Entry
