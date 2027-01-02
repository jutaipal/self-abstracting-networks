import Std

namespace Propagation
variable {V S : Type}

/-- Directed dependency of one update, including self-edges for persistence. -/
def LocalStep (edge : V → V → Prop) (step : (V → S) → V → S) :=
  ∀ x y v, (∀ u, edge u v → x u = y u) → step x v = step y v

def run (step : (V → S) → V → S) (x : V → S) : Nat → V → S
  | 0 => x
  | n+1 => step (run step x n)

inductive Route (edge : V → V → Prop) (a : V) : Nat → V → Prop where
  | start : Route edge a 0 a
  | hop {n u v} : Route edge a n u → edge u v → Route edge a (n+1) v

/-- Trace actual changes back through local updates, keeping the background fixed. -/
theorem propagation {edge : V → V → Prop} {step : (V → S) → V → S}
    (locality : LocalStep edge step) (x y : V → S) (a : V)
    (fixed : ∀ v, v ≠ a → x v = y v) (n : Nat) (b : V)
    (observed : run step x n b ≠ run step y n b) : Route edge a n b := by
  induction n generalizing b with
  | zero =>
    by_cases h : b = a
    · subst b
      exact .start
    · exact False.elim (observed (fixed b h))
  | succ n ih =>
    have cause : ∃ u, edge u b ∧ run step x n u ≠ run step y n u := by
      apply Classical.byContradiction
      intro h
      apply observed
      apply locality
      intro u e
      exact Classical.byContradiction (fun ne => h ⟨u,e,ne⟩)
    obtain ⟨u,e,ne⟩ := cause
    exact .hop (ih u ne) e

/-- One message may be carried by each hop, with a declared maximum
    displacement in an independently supplied coordinate system. -/
theorem cone {edge : V → V → Prop} {a b : V} {n : Nat} (pos : V → Int)
    (speed : Int) (cap : ∀ i j, edge i j → pos j ≤ pos i + speed)
    (r : Route edge a n b) : pos b ≤ pos a + n * speed := by
  induction r with
  | start => simp
  | @hop n u v _ e ih =>
    have := cap u v e
    have cast : ((n+1 : Nat) : Int) = (n : Int) + 1 := by omega
    rw [cast,Int.add_mul,Int.one_mul]
    omega

/-- Sharpness as an existence claim. A Boolean flood realizes exactly
    the reachable vertices at each time, even for a branching network. -/
def flood (V : Type) (edge : V → V → Bool) (next : V → List V)
    (x : V → Bool) (b : V) := (next b).any (fun u => edge u b && x u)

theorem flood_reach (edge : V → V → Bool) (next : V → List V)
    (full : ∀ u v, edge u v = true → u ∈ next v)
    (a : V) [DecidableEq V] (n : Nat) (b : V) :
    run (flood V edge next) (fun u => decide (u = a)) n b = true ↔
      Route (fun i j => edge i j = true) a n b := by
  induction n generalizing b with
  | zero =>
    simp only [run,decide_eq_true_eq]
    constructor
    · rintro rfl
      exact .start
    · intro h
      cases h
      rfl
  | succ n ih =>
    simp only [run,flood,List.any_eq_true,Bool.and_eq_true]
    constructor
    · rintro ⟨u,_,e,h⟩
      exact .hop ((ih u).mp h) e
    · intro h
      cases h with
      | @hop _ u _ r e => exact ⟨u,full u b e,e,(ih u).mpr r⟩

#print axioms propagation
#print axioms cone
#print axioms flood_reach
end Propagation
