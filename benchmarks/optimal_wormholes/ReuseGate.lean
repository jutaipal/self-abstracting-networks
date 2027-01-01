import ReusePass

namespace Wormhole.Nested.Reuse
open Wormhole.Nested.Stop Wormhole.Nested.Single Wormhole.Nested.Entry Wormhole.Nested.Deep

/-- No raw row argument. All scalars except the two price summaries are
public dimensions, the initial ledger or metadata of the compiled mask. -/
def decideBlock (route : Bool) (n budget cap paid deployCost block sharedCost
    oldPrice bitPrice unitPrice rent : Nat) (bs : Bands) : Bool :=
  let a := quoteBands bs
  let sharedPrice := bitPrice*(1+8*n+storage a.2+3*n+rent) + unitPrice*sharedCost
  decide (0 < n) && route && decide (paid+block+deployCost ≤ budget) &&
    (a.1 && decide (storage a.2 ≤ cap) && decide (paid+block+sharedCost ≤ budget) &&
      decide (sharedPrice + unitPrice*block < oldPrice))

def decideFrom (d : Problem) (p : Price) (s : Summary) (m : Meter) :=
  decideBlock (clear d.nest d.data.length) d.data.length d.budget d.capacity m.r.paid
    (deploy d m.r.best) (rate d (first d)) (Deep.work d) (price d p s) p.bits p.work d.rent s.cells

def usePass (d : Problem) (p : Price) :=
  decide (fitsPass d) && decide (0 < p.work) && takePass d p

/-- Both outputs are obtained from the same resident chunk. Skipped
and zero-price passes use the existing controller unmodified. -/
def decideOnce (d : Problem) (p : Price) : Meter × Bool :=
  if usePass d p then
    let s := ingest d p d.data
    let m := resident d p s
    (m,decideFrom d p s m)
  else (Entry.choose d p,false)

def solve (d : Problem) (p : Price) :=
  let (m,buy) := decideOnce d p
  if buy then advance d p (first d) m else m

theorem pass_seed {d p} (h : usePass d p = true) :
    Entry.choose d p = seed d p := by
  simp only [usePass,Bool.and_eq_true,decide_eq_true_eq] at h
  simp [Entry.choose,h.1.1,Nat.ne_of_gt h.1.2,h.2]

theorem incumbent (d : Problem) (p : Price) : (decideOnce d p).1 = Entry.choose d p := by
  unfold decideOnce
  split
  next h => simp only [cached,pass_seed h]
  · rfl

def available (d : Problem) (p : Price) :=
  usePass d p = true ∧ 0 < d.data.length ∧ clear d.nest d.data.length = true ∧
  funded d (first d) (Entry.choose d p)

theorem agrees (d : Problem) (p : Price) :
    (decideOnce d p).2 = true ↔
      available d p ∧ winsBlock d p (Entry.choose d p) 0 = true := by
  unfold available decideOnce
  split
  next h =>
    simp only [decideFrom,decideBlock,cached,cached_price,joint,pass_seed h,winsBlock,
      quoteValue,bill,Nat.zero_add,funded,Bool.and_eq_true,decide_eq_true_eq,h,true_and,and_assoc]
  next h => simp [h]

theorem prior_root {d p} (h : available d p) :
    (Entry.choose d p).r.todo = [start d.data.length] := by
  rw [pass_seed h.1]; rfl

theorem actual (d : Problem) (p : Price) :
    solve d p = if (decideOnce d p).2 then advance d p (first d) (Entry.choose d p)
                else Entry.choose d p := by
  rw [← incumbent]
  unfold solve
  cases decideOnce d p
  rfl

theorem zero_surcharge (d : Problem) (p : Price) (m : Meter) :
    afterBlock d p m 0 = advance d p (first d) m := by
  have h : debit m 0 = m := by simp [debit,prepay]
  rw [afterBlock,h]

theorem when_to_buy {d : Problem} (p : Price) (budget : d.data.length+d.data.length ≤ d.budget) :
    (decideOnce d p).2 = true ↔
      available d p ∧ total d p (advance d p (first d) (Entry.choose d p)).r <
                        total d p (Entry.choose d p).r := by
  rw [agrees]
  by_cases h : available d p
  · have money : (Entry.choose d p).r.paid + bill d 0 +
        deploy d (Entry.choose d p).r.best ≤ d.budget := by
      simpa [bill] using h.2.2.2
    rw [pays_iff (choice_safe p budget) h.2.1 h.2.2.1 (prior_root h) money,zero_surcharge]
  · simp [h]

theorem safe {d : Problem} (p : Price) (budget : d.data.length+d.data.length ≤ d.budget) :
    Good d p (solve d p) := by
  rw [actual]
  split
  next yes =>
    have av := ((agrees d p).mp yes).1
    apply (advanced (choice_safe p budget) _).1
    simp [active,prior_root av,av.2.2.2]
  · exact choice_safe p budget

/-- Each rejection has exactly the old paid cost. An accepted block
must strictly improve it. The result holds job by job. -/
theorem dominates {d : Problem} (p : Price) (budget : d.data.length+d.data.length ≤ d.budget) :
    total d p (solve d p).r ≤ total d p (Entry.choose d p).r ∧
    ((decideOnce d p).2 = true ↔ total d p (solve d p).r < total d p (Entry.choose d p).r) := by
  rw [actual]
  split
  next yes =>
    have win := ((when_to_buy p budget).mp yes).2
    exact ⟨Nat.le_of_lt win,iff_of_true yes win⟩
  next no => simp [no]

/-- Whenever the paid second scan would have launched, removing that
increment cannot invalidate or erase its improvement. -/
theorem preserves_buy {d : Problem} (p : Price) (budget : d.data.length+d.data.length ≤ d.budget)
    (go : Deep.enter d p (Entry.choose d p) = true) : (decideOnce d p).2 = true := by
  have x := Bool.and_eq_true_iff.mp go
  obtain ⟨qa,sc⟩ := Bool.and_eq_true_iff.mp x.1
  obtain ⟨pos,root,_⟩ := asked qa
  obtain ⟨route,cash,_⟩ := checked sc
  have v := choice_safe p budget
  have lower := first_floor v pos route root cash
  have better := (pays_iff v pos route root cash).mp x.2
  rw [zero_surcharge] at lower
  apply (when_to_buy p budget).mpr
  refine ⟨⟨?_,pos,route,?_⟩,by omega⟩
  · simp only [ask,Bool.and_eq_true,decide_eq_true_eq] at qa
    simp only [usePass,Bool.and_eq_true,decide_eq_true_eq]
    exact ⟨⟨qa.1.1.2,qa.1.1.1.1⟩,qa.1.2⟩
  · unfold funded
    unfold bill at cash
    omega

end Wormhole.Nested.Reuse
