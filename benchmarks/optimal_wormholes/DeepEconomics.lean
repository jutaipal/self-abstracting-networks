import DeepProof

/-! The value of buying the selector itself. The comparison holds for a
charged decision on every member of the population being compared. -/
namespace Wormhole.Nested.Deep
open Wormhole.Nested.Stop Wormhole.Nested.Single

theorem monotone_probe {d : Problem} {p : Price} {a z : Nat} (le : a ≤ z) (b s : State) :
    val d p (improve d p a b s) ≤ val d p (improve d p z b s) := by
  unfold improve
  split
  next cheap =>
    have h := of_decide_eq_true (Bool.and_eq_true_iff.mp cheap).2
    split
    · exact Nat.le_refl _
    · exact Nat.le_of_lt h
  next no =>
    split
    next yes =>
      simp only [Bool.and_eq_true,passes,decide_eq_true_eq] at no yes
      obtain ⟨⟨⟨⟨⟨x,y⟩,c⟩,u⟩,v⟩,j⟩ := yes
      exact False.elim (no ⟨⟨⟨⟨⟨x,y⟩,by omega⟩,u⟩,v⟩,j⟩)
    · exact Nat.le_refl _

/-- Even if a fee changes budget pruning, the first-block result cannot
become cheaper. The branch order condition is important here. -/
theorem first_floor {d : Problem} {p : Price} {m : Meter} {f : Nat} (v : Good d p m)
    (pos : 0 < d.data.length) (route : clear d.nest d.data.length = true)
    (root : m.r.todo = [start d.data.length])
    (money : m.r.paid + bill d f + deploy d m.r.best ≤ d.budget) :
    total d p (afterBlock d p m 0).r + p.work*f ≤ total d p (afterBlock d p m f).r := by
  have eq : ∀ j, j ≤ f → total d p (afterBlock d p m j).r =
      val d p (improve d p (m.r.paid + bill d j) m.r.best (target d)) +
        p.work*(m.r.paid + bill d j) := by
    intro j le
    have cash : m.r.paid + bill d j + deploy d m.r.best ≤ d.budget := by
      unfold bill at money ⊢
      omega
    have paid := (advanced (debit_good v (f:=j) (by unfold bill at cash; omega))
      (ready root cash)).2.1
    have best : (afterBlock d p m j).r.best =
        improve d p (m.r.paid + bill d j) m.r.best (target d) := by
      simp only [afterBlock,advance,debit,prepay,root,bill,first,← Nat.add_assoc]
      exact exact_block route (first_front pos route) .root rfl (by simp [later])
    rw [total,best,afterBlock,paid]
    simp only [debit,prepay,bill,Nat.add_assoc]
  rw [eq 0 (Nat.zero_le _),eq f (Nat.le_refl _)]
  have h := monotone_probe (d:=d) (p:=p)
    (show m.r.paid + bill d 0 ≤ m.r.paid + bill d f by unfold bill; omega)
    m.r.best (target d)
  simp only [bill,Nat.mul_add,Nat.mul_zero] at h ⊢
  omega

def twoBills (d : Problem) := rate d (first d) + rate d (first d + first d)

/-- Any controller that pays f and then stops, buys the first block, or
buys two or more blocks in this schedule. A certified global floor can
exclude every longer prefix without enumerating possible controllers. -/
theorem oracle_floor {d : Problem} {p : Price} {m : Meter} {f floor : Nat} (v : Good d p m)
    (pos : 0 < d.data.length) (route : clear d.nest d.data.length = true)
    (root : m.r.todo = [start d.data.length])
    (minimum : ∀ s g, Represents d s g → floor ≤ value d p s g)
    (bound : val d p m.r.best ≤ floor + p.work*twoBills d)
    {r : Run} (good : Valid d p r)
    (plan : r = (debit m f).r ∨
      (m.r.paid + bill d f + deploy d m.r.best ≤ d.budget ∧ r = (afterBlock d p m f).r) ∨
      m.r.paid + f + twoBills d ≤ r.paid) :
    min (total d p m.r) (total d p (afterBlock d p m 0).r) + p.work*f ≤ total d p r := by
  rcases plan with stop|⟨money,one⟩|many
  · rw [stop,debit_total]
    omega
  · rw [one]
    exact Nat.le_trans (Nat.add_le_add_right (Nat.min_le_right ..) _) (first_floor v pos route root money)
  · have h := later_ceiling (d:=d) (p:=p) (m:=debit m f)
      (second:=twoBills d) minimum bound good many
    rw [debit_total] at h
    omega

/-- Gain before metering and minimum charge for consulting the selector
on an individual job, both in the same integer currency. -/
structure Opportunity where
  prior : Nat
  best : Nat
  cost : Nat
  actual : Nat

def headroom (x : Opportunity) := x.prior - x.best
def perfect (x : Opportunity) := min x.prior x.best + x.cost

theorem balance (xs : List Opportunity) :
    (xs.map perfect).sum + (xs.map headroom).sum =
      (xs.map Opportunity.prior).sum + (xs.map Opportunity.cost).sum := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    simp only [List.map_cons,List.sum_cons]
    unfold perfect headroom at *
    omega

/-- Exact break-even point for an otherwise clairvoyant paid selector.
For a real selector this is only a necessary condition for improvement. -/
theorem break_even (xs : List Opportunity) :
    (xs.map perfect).sum < (xs.map Opportunity.prior).sum ↔
      (xs.map Opportunity.cost).sum < (xs.map headroom).sum := by
  have := balance xs
  omega

theorem no_net_gain (xs : List Opportunity)
    (lower : ∀ x ∈ xs, perfect x ≤ x.actual)
    (small : (xs.map headroom).sum ≤ (xs.map Opportunity.cost).sum) :
    (xs.map Opportunity.prior).sum ≤ (xs.map Opportunity.actual).sum := by
  have h := mt (break_even xs).mp (Nat.not_lt.mpr small)
  apply Nat.le_trans (Nat.le_of_not_gt h)
  clear h small
  induction xs with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    simp only [List.map_cons,List.sum_cons]
    exact Nat.add_le_add (lower x (by simp)) (ih fun y hy => lower y (by simp [hy]))

end Wormhole.Nested.Deep
