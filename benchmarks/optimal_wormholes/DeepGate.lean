import DeepPrice

/-! One paid question after the entry pass. Success runs Single.advance
with the unchanged frontier. Failure keeps all decision costs. -/
namespace Wormhole.Nested.Deep
open Wormhole.Nested.Stop Wormhole.Nested.Single Wormhole.Nested.Entry

def debit (m : Meter) (f : Nat) : Meter :=
  {m with r := prepay m.r f, setup := m.setup + f}

theorem debit_total (d : Problem) (p : Price) (m : Meter) (f : Nat) :
    total d p (debit m f).r = total d p m.r + p.work*f := by
  simp [debit,prepay,total,Nat.mul_add,Nat.add_assoc]

theorem debit_good {d p m f} (v : Good d p m)
    (cash : m.r.paid + f + deploy d m.r.best ≤ d.budget) : Good d p (debit m f) := by
  refine ⟨paid_valid v.valid cash,v.bound,?_,?_,v.counted⟩
  · rw [debit_total]
    exact Nat.le_trans v.minimum (Nat.le_add_right ..)
  · simp only [debit,prepay,v.ledger]
    omega

def afterBlock (d : Problem) (p : Price) (m : Meter) (f : Nat) :=
  advance d p (first d) (debit m f)

def bill (d : Problem) (f : Nat) := f + rate d (first d)

def winsBlock (d : Problem) (p : Price) (m : Meter) (f : Nat) :=
  let a := assess d
  a.1 && decide (storage a.2 ≤ d.capacity) &&
    decide (m.r.paid + bill d f + work d ≤ d.budget) &&
    decide (quoteValue d p a.2 + p.work * bill d f < val d p m.r.best)

theorem ready {d : Problem} {m : Meter} {f : Nat}
    (root : m.r.todo = [start d.data.length])
    (money : m.r.paid + bill d f + deploy d m.r.best ≤ d.budget) :
    active d (first d) (debit m f) = true := by
  simp [active,funded,debit,prepay,root,Nat.add_assoc] at *
  simpa [bill,Nat.add_assoc] using money

/-- The fee is in both the feasibility test and the objective. This
equivalence uses the executable search, including its pruning tests. -/
theorem pays_iff {d : Problem} {p : Price} {m : Meter} {f : Nat} (v : Good d p m)
    (pos : 0 < d.data.length) (route : clear d.nest d.data.length = true)
    (root : m.r.todo = [start d.data.length])
    (money : m.r.paid + bill d f + deploy d m.r.best ≤ d.budget) :
    winsBlock d p m f = true ↔ total d p (afterBlock d p m f).r < total d p m.r := by
  have cash : m.r.paid + f + deploy d m.r.best ≤ d.budget := by unfold bill at money; omega
  have a := advanced (debit_good v cash) (ready root money)
  have paid : (afterBlock d p m f).r.paid = m.r.paid + bill d f := by
    rw [afterBlock,a.2.1]
    simp [debit,prepay,bill,Nat.add_assoc]
  have eq : (afterBlock d p m f).r.best =
      improve d p (m.r.paid + bill d f) m.r.best (target d) := by
    simp only [afterBlock,advance,debit,prepay,root,bill,first,← Nat.add_assoc]
    exact exact_block route (first_front pos route) .root rfl (by simp [later])
  have less : total d p (afterBlock d p m f).r < total d p m.r ↔
      val d p (afterBlock d p m f).r.best + p.work * bill d f < val d p m.r.best := by
    unfold total
    rw [paid,Nat.mul_add]
    omega
  rw [less,eq]
  simp only [winsBlock,Bool.and_eq_true,decide_eq_true_eq]
  unfold improve
  split
  next yes =>
    have props := (priced ..).mp (Bool.and_eq_true_iff.mp yes).1
    rw [target_price]
    exact ⟨fun h => h.2,fun h => ⟨⟨⟨props.1,props.2.1⟩,props.2.2⟩,h⟩⟩
  next no =>
    simp only [Bool.and_eq_true,decide_eq_true_eq,priced,target_price] at no
    constructor
    · rintro ⟨⟨⟨a,b⟩,c⟩,e⟩
      exact False.elim (no ⟨⟨a,b,c⟩,by omega⟩)
    · intro impossible
      omega

/-- A one-unit decision on every funded attempt. Joining n input
intervals requires another n-1 units. The public cost model is fixed. -/
def testCost (d : Problem) := 1 + (d.data.length-1)

def ask (d : Problem) (p : Price) (m : Meter) :=
  decide (0 < p.work) && decide (0 < d.data.length) &&
  decide (fitsPass d) && takePass d p &&
  decide (m.r.paid + 1 + deploy d m.r.best ≤ d.budget)

def screen (d : Problem) (p : Price) (m : Meter) :=
  let f := testCost d
  clear d.nest d.data.length &&
    decide (m.r.paid + bill d f + deploy d m.r.best ≤ d.budget) &&
    decide (total d p m.r + p.work*f < baseline d p) &&
    decide (quoteValue d p d.width + p.work * bill d f < val d p m.r.best)

theorem ceiling {d p m f} (yes : winsBlock d p m f = true) :
    quoteValue d p d.width + p.work * bill d f < val d p m.r.best := by
  have h := of_decide_eq_true (Bool.and_eq_true_iff.mp yes).2
  have le : d.width ≤ (assess d).2 := by rw [(assessment d).2]; exact body_floor ..
  apply Nat.lt_of_le_of_lt _ h
  unfold quoteValue storage
  apply Nat.add_le_add_right
  apply Nat.add_le_add_right
  apply Nat.mul_le_mul_left
  omega

def enter (d : Problem) (p : Price) (m : Meter) :=
  ask d p m && screen d p m && winsBlock d p m (testCost d)

def extra (d : Problem) (p : Price) (m : Meter) :=
  if ask d p m then if screen d p m then testCost d else 1 else 0

def runDeep (d : Problem) (p : Price) :=
  let m := Entry.choose d p
  if enter d p m then afterBlock d p m (testCost d) else debit m (extra d p m)

theorem asked {d p} (h : ask d p (Entry.choose d p) = true) :
    0 < d.data.length ∧ (Entry.choose d p).r.todo = [start d.data.length] ∧
    (Entry.choose d p).r.paid + 1 + deploy d (Entry.choose d p).r.best ≤ d.budget := by
  simp only [ask,Bool.and_eq_true,decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨price,n⟩,room⟩,yes⟩,cash⟩ := h
  refine ⟨n,?_,cash⟩
  simp [Entry.choose,room,Nat.ne_of_gt price,yes,seed]

theorem checked {d p m} (h : screen d p m = true) :
    clear d.nest d.data.length = true ∧
    m.r.paid + bill d (testCost d) + deploy d m.r.best ≤ d.budget ∧
    total d p m.r + p.work*testCost d < baseline d p := by
  simp only [screen,Bool.and_eq_true,decide_eq_true_eq] at h
  exact ⟨h.1.1.1,h.1.1.2,h.1.2⟩

theorem safe {d : Problem} (p : Price) (funds : d.data.length + d.data.length ≤ d.budget) :
    Good d p (runDeep d p) := by
  have v := choice_safe p funds
  unfold runDeep
  dsimp only
  split
  next go =>
    obtain ⟨qa,sc⟩ := Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp go).1
    have cash := (checked sc).2.1
    apply (advanced _ (ready (asked qa).2.1 cash)).1
    apply debit_good v
    unfold bill at cash
    omega
  · apply debit_good v
    unfold extra
    split
    next a =>
      split
      next s =>
        have cash := (checked s).2.1
        unfold bill at cash
        omega
      · exact (asked a).2.2
    · simpa using v.valid.cash

theorem paid_improvement {d : Problem} (p : Price) (funds : d.data.length + d.data.length ≤ d.budget) :
    enter d p (Entry.choose d p) = true ↔
      total d p (runDeep d p).r < total d p (Entry.choose d p).r := by
  unfold runDeep
  dsimp only
  split
  next go =>
    have x := (Bool.and_eq_true_iff.mp go)
    obtain ⟨qa,sc⟩ := Bool.and_eq_true_iff.mp x.1
    obtain ⟨n,root,_⟩ := asked qa
    obtain ⟨route,cash,_⟩ := checked sc
    exact iff_of_true go ((pays_iff (choice_safe p funds) n route root cash).mp x.2)
  next no =>
    rw [debit_total]
    exact iff_of_false no (by omega)

end Wormhole.Nested.Deep
