import SelfAbstraction.RecursiveAccessibility

namespace SelfAbstraction.EndogenousHierarchy

open Set

/-- A rule is a set of prerequisite primitives and a resulting primitive.
    Ordered tensor tuples are mapped to sets only for reachability;
    the observed rule table may still retain order and relation labels. -/
def RuleClosed {α : Type*} (R : Set (Set α × α)) (S : Set α) : Prop :=
  ∀ P c, (P,c) ∈ R → P ⊆ S → c ∈ S

/-- Intersection of all rule-closed supersets of the anchors. -/
def ruleClosure {α : Type*} (R : Set (Set α × α)) (A : Set α) : Set α :=
  {x | ∀ S, A ⊆ S → RuleClosed R S → x ∈ S}

theorem anchors_in_closure {α : Type*} (R : Set (Set α × α)) (A : Set α) :
    A ⊆ ruleClosure R A := by
  intro x hx S hAS _
  exact hAS hx

theorem closure_least {α : Type*} (R : Set (Set α × α)) (A S : Set α)
    (hAS : A ⊆ S) (hS : RuleClosed R S) :
    ruleClosure R A ⊆ S := by
  intro x hx
  exact hx S hAS hS

theorem closure_closed {α : Type*} (R : Set (Set α × α)) (A : Set α) :
    RuleClosed R (ruleClosure R A) := by
  intro P c hr hp S hAS hS
  apply hS P c hr
  intro x hx
  exact (hp hx) S hAS hS

theorem closure_mono {α : Type*} (R : Set (Set α × α)) (A B : Set α)
    (hAB : A ⊆ B) : ruleClosure R A ⊆ ruleClosure R B := by
  intro x hx
  exact hx (ruleClosure R B) (hAB.trans (anchors_in_closure R B)) (closure_closed R B)

theorem closure_idempotent {α : Type*} (R : Set (Set α × α)) (A : Set α) :
    ruleClosure R (ruleClosure R A) = ruleClosure R A := by
  ext x
  constructor
  · exact fun hx => closure_least R (ruleClosure R A) (ruleClosure R A)
      (fun _ h => h) (closure_closed R A) hx
  · exact fun hx => anchors_in_closure R (ruleClosure R A) hx

/-- Every sound forward step remains in the true closure. -/
theorem add_sound {α : Type*} (R : Set (Set α × α)) (A S P : Set α) (c : α)
    (hs : S ⊆ ruleClosure R A) (hp : P ⊆ S) (hr : (P,c) ∈ R) :
    insert c S ⊆ ruleClosure R A := by
  intro x hx
  rcases Set.mem_insert_iff.mp hx with h | h
  · subst x
    exact closure_closed R A P c hr (hp.trans hs)
  · exact hs h

/-- The bank at exhaustion is exactly the least closed superset:
    no preassigned depth or topological order is needed. -/
theorem exhaustive_bank_exact {α : Type*} (R : Set (Set α × α)) (A S : Set α)
    (hsound : S ⊆ ruleClosure R A) (ha : A ⊆ S) (hc : RuleClosed R S) :
    S = ruleClosure R A := by
  ext x
  exact ⟨fun hx => hsound hx, fun hx => closure_least R A S ha hc hx⟩

theorem closed_inter {α : Type*} (R : Set (Set α × α)) (A B : Set α)
    (ha : RuleClosed R A) (hb : RuleClosed R B) : RuleClosed R (A ∩ B) := by
  intro P c hr hp
  exact ⟨ha P c hr (fun x hx => (hp hx).1),
         hb P c hr (fun x hx => (hp hx).2)⟩

/-- Cross-talk and noise can each consume one margin b.
    Strict signal margin >4b yields exact signed support. -/
theorem interference_threshold (b a c e s : ℝ)
    (hb : 0 < b) (ha : 4*b < a) (hc : |c| ≤ b) (he : |e| ≤ b)
    (hs : s = -1 ∨ s = 0 ∨ s = 1) :
    SelfAbstraction.RecursiveAccessibility.signedCode b (a*s+c+e) = s := by
  have hc' := abs_le.mp hc
  have he' := abs_le.mp he
  rcases hs with h | h | h
  · subst s
    have h1 : ¬ 2*b < a*(-1)+c+e := by nlinarith [hc'.2, he'.2]
    have h2 : a*(-1)+c+e < -(2*b) := by nlinarith [hc'.2, he'.2]
    rw [SelfAbstraction.RecursiveAccessibility.signedCode, if_neg h1, if_pos h2]
  · subst s
    have h1 : ¬ 2*b < a*0+c+e := by nlinarith [hc'.2, he'.2]
    have h2 : ¬ a*0+c+e < -(2*b) := by nlinarith [hc'.1, he'.1]
    rw [SelfAbstraction.RecursiveAccessibility.signedCode, if_neg h1, if_neg h2]
  · subst s
    have h1 : 2*b < a*1+c+e := by nlinarith [hc'.1, he'.1]
    rw [SelfAbstraction.RecursiveAccessibility.signedCode, if_pos h1]

end SelfAbstraction.EndogenousHierarchy
