import ReuseProof

namespace Wormhole.Nested.Reuse
open Wormhole.Nested.Stop Wormhole.Nested.Single Wormhole.Nested.Entry Wormhole.Nested.Deep

/-- When deployment ends search, the traversal stack can be discarded.
Charge the full block even when constructing the winning state directly. -/
def outputOnly (d : Problem) (p : Price) : State × Nat :=
  let (m,buy) := decideOnce d p
  if buy then (target d,m.r.paid + rate d (first d)) else (m.r.best,m.r.paid)

theorem output_exact {d : Problem} (p : Price)
    (budget : d.data.length+d.data.length ≤ d.budget) :
    outputOnly d p = ((solve d p).r.best,(solve d p).r.paid) := by
  have formula : outputOnly d p = if (decideOnce d p).2 then
      (target d,(Entry.choose d p).r.paid + rate d (first d))
    else ((Entry.choose d p).r.best,(Entry.choose d p).r.paid) := by
    rw [← incumbent]
    unfold outputOnly
    cases decideOnce d p
    rfl
  rw [formula,actual]
  split
  next yes =>
    obtain ⟨av,strict⟩ := (when_to_buy p budget).mp yes
    have paid := (advanced (choice_safe p budget)
      (show active d (first d) (Entry.choose d p) = true by
        simp [active,prior_root av,av.2.2.2])).2.1
    have best : (advance d p (first d) (Entry.choose d p)).r.best =
        improve d p ((Entry.choose d p).r.paid + rate d (first d))
          (Entry.choose d p).r.best (target d) := by
      simp only [advance,prepay,prior_root av,first]
      exact exact_block av.2.2.1 (first_front av.2.1 av.2.2.1) .root rfl (by simp [later])
    rw [best,paid]
    unfold improve
    split
    · rfl
    next no =>
      unfold total at strict
      rw [best,paid] at strict
      unfold improve at strict
      rw [if_neg no,Nat.mul_add] at strict
      omega
  · rfl

def outputCost (d : Problem) (p : Price) :=
  let (s,k) := outputOnly d p
  val d p s + p.work*k

theorem cost_exact {d : Problem} (p : Price)
    (budget : d.data.length+d.data.length ≤ d.budget) :
    outputCost d p = total d p (solve d p).r := by
  unfold outputCost
  rw [output_exact p budget]
  rfl

/-- Attainable worst-case error, in the same integer coordinates.
Each allowance must be secured separately. -/
theorem transfer {truth observation prediction c e : Nat}
    (cal : observation ≤ truth+c ∧ truth ≤ observation+c)
    (codec : prediction ≤ observation+e ∧ observation ≤ prediction+e) :
    prediction ≤ truth+(c+e) ∧ truth ≤ prediction+(c+e) := by omega

theorem tight (c e : Nat) :
    ∃ t x y : Nat, (x ≤ t+c ∧ t ≤ x+c) ∧ (y ≤ x+e ∧ x ≤ y+e) ∧ y = t+(c+e) := by
  exact ⟨0,c,c+e,by omega⟩

end Wormhole.Nested.Reuse
