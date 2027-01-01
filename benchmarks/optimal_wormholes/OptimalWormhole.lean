import Std

/-! A priced, finitely branching edit system. The state can include data,
a current program, scratch objects, a clock and any persistent dictionary.
No finiteness assumption on the state or action types is needed. -/

namespace Wormhole

variable {X : Type}

/-- Return the first minimum. An empty list has no minimiser. -/
def pick (price : X → Nat) : List X → Option X
  | [] => none
  | x::xs =>
    match pick price xs with
    | none => some x
    | some y => if price x ≤ price y then some x else some y

theorem pick_none {price : X → Nat} {xs : List X} :
    pick price xs = none ↔ xs = [] := by
  cases xs with
  | nil => simp [pick]
  | cons x xs =>
    simp only [pick]
    split
    · simp
    · split <;> simp

theorem pick_best {price : X → Nat} {xs : List X} {x : X}
    (h : pick price xs = some x) :
    x ∈ xs ∧ ∀ y ∈ xs, price x ≤ price y := by
  induction xs generalizing x with
  | nil => simp [pick] at h
  | cons a tail ih =>
    simp only [pick] at h
    cases he : pick price tail with
    | none =>
      have ht := pick_none.mp he
      simp [he] at h
      subst x
      simp [ht]
    | some b =>
      have hb := ih he
      simp only [he] at h
      by_cases hle : price a ≤ price b
      · simp [hle] at h
        subst x
        exact ⟨by simp, fun y hy => (List.mem_cons.mp hy).elim
          (fun eq => by rw [eq]; exact Nat.le_refl _) (fun mem => Nat.le_trans hle (hb.2 y mem))⟩
      · simp [hle] at h
        subst x
        refine ⟨List.mem_cons.mpr (.inr hb.1), ?_⟩
        intro y hy
        rcases List.mem_cons.mp hy with eq | mem
        · rw [eq]
          omega
        · exact hb.2 y mem

structure Edge (S A : Type) where
  action : A
  dst : S
  extra : Nat := 0
  deriving Repr

abbrev Route (S A : Type) := List (Edge S A)
variable {S A : Type}

structure System (S A : Type) where
  next : S → List (Edge S A)
  bits : S → Nat
  error : S → Nat
  terminal : S → Bool := fun _ => true

/-- One tick plus any extra work. An idle step still consumes a tick. -/
def work : Route S A → Nat
  | [] => 0
  | h::t => 1 + h.extra + work t

def finish (s : S) : Route S A → S
  | [] => s
  | h::t => finish h.dst t

def legal (g : System S A) (s : S) : Route S A → Prop
  | [] => True
  | h::t => h ∈ g.next s ∧ legal g h.dst t

def peak (g : System S A) (s : S) : Route S A → Nat
  | [] => g.bits s
  | h::t => max (g.bits s) (peak g h.dst t)

/-- Include stopping at every depth. The work filter handles heterogeneous edges. -/
def paths (g : System S A) (s : S) : Nat → List (Route S A)
  | 0 => [[]]
  | n+1 => [] :: (g.next s).flatMap fun h => (paths g h.dst n).map (List.cons h)

theorem paths_iff {g : System S A} {s : S} {p : Route S A} {n : Nat} :
    p ∈ paths g s n ↔ legal g s p ∧ p.length ≤ n := by
  induction n generalizing s p with
  | zero => cases p <;> simp [paths, legal]
  | succ n ih =>
    cases p with
    | nil => simp [paths, legal]
    | cons h t =>
      simp [paths, List.mem_flatMap, List.mem_map, ih, legal, and_assoc, and_left_comm, and_comm]

theorem length_le_work (p : Route S A) : p.length ≤ work p := by
  induction p with
  | nil => simp [work]
  | cons h t ih =>
    simp only [List.length_cons, work]
    omega

/-- The peak ceiling and endpoint loss are different constraints.
Transient scratch states need not be deployable. -/
structure Limits where
  budget : Nat
  planning : Nat
  tolerance : Nat
  ceiling : Nat
  deriving Repr

def admissible (g : System S A) (s : S) (l : Limits) (p : Route S A) : Prop :=
  legal g s p ∧ l.planning + work p ≤ l.budget ∧
  g.terminal (finish s p) = true ∧ g.error (finish s p) ≤ l.tolerance ∧
  peak g s p ≤ l.ceiling

def candidates (g : System S A) (s : S) (l : Limits) : List (Route S A) :=
  (paths g s (l.budget - l.planning)).filter fun p =>
    decide (l.planning + work p ≤ l.budget) && g.terminal (finish s p) &&
    decide (g.error (finish s p) ≤ l.tolerance) && decide (peak g s p ≤ l.ceiling)

theorem candidates_iff {g : System S A} {s : S} {l : Limits} {p : Route S A} :
    p ∈ candidates g s l ↔ admissible g s l p := by
  have hw := length_le_work p
  simp only [candidates, List.mem_filter, paths_iff, Bool.and_eq_true, decide_eq_true_eq,
    admissible]
  constructor
  · rintro ⟨⟨hx, _⟩, ⟨⟨⟨hw', ht⟩, he⟩, hc⟩⟩
    exact ⟨hx, hw', ht, he, hc⟩
  · rintro ⟨hx, hw', ht, he, hc⟩
    exact ⟨⟨hx, by omega⟩, ⟨⟨⟨hw', ht⟩, he⟩, hc⟩⟩

def solve (g : System S A) (s : S) (l : Limits) (rank : Route S A → Nat) :=
  pick rank (candidates g s l)

theorem optimal {g : System S A} {s : S} {l : Limits} {rank : Route S A → Nat}
    {p : Route S A} (h : solve g s l rank = some p) :
    admissible g s l p ∧ ∀ q, admissible g s l q → rank p ≤ rank q := by
  obtain ⟨hp, hm⟩ := pick_best h
  exact ⟨candidates_iff.mp hp, fun q hq => hm q (candidates_iff.mpr hq)⟩

theorem infeasible_iff {g : System S A} {s : S} {l : Limits} {rank : Route S A → Nat} :
    solve g s l rank = none ↔ ¬ ∃ p, admissible g s l p := by
  rw [solve, pick_none]
  constructor
  · rintro he ⟨p,hp⟩
    have hm := candidates_iff.mpr hp
    simp [he] at hm
  · intro h
    cases he : candidates g s l with
    | nil => rfl
    | cons p ps => exact False.elim (h ⟨p, candidates_iff.mp (by rw [he]; simp)⟩)

/-- Two distinct uses of exactly the same search. -/
def mdl (g : System S A) (s : S) (p : Route S A) := g.bits (finish s p)
def barrier (g : System S A) (s : S) (p : Route S A) := peak g s p - g.bits s

theorem start_le_peak (g : System S A) (s : S) (p : Route S A) :
    g.bits s ≤ peak g s p := by
  cases p with
  | nil => exact Nat.le_refl _
  | cons h t => exact Nat.le_max_left _ _

/-- The output is the exact threshold for reaching an allowed endpoint.
The cap can be tightened or loosened relative to the original successful run. -/
theorem minimax_iff {g : System S A} {s : S} {l : Limits} {p : Route S A}
    (h : solve g s l (barrier g s) = some p) (height : Nat) :
    barrier g s p ≤ height ↔
      ∃ q, admissible g s {l with ceiling := g.bits s + height} q := by
  obtain ⟨hp, hmin⟩ := optimal h
  rcases hp with ⟨hl,hw,ht,he,hc⟩
  constructor
  · intro hb
    refine ⟨p,hl,hw,ht,he,?_⟩
    change peak g s p ≤ g.bits s + height
    unfold barrier at hb
    omega
  · rintro ⟨q,hq⟩
    rcases hq with ⟨hl',hw',ht',he',hc'⟩
    change peak g s q ≤ g.bits s + height at hc'
    by_cases hlow : peak g s q ≤ l.ceiling
    · have hg := hmin q ⟨hl',hw',ht',he',hlow⟩
      unfold barrier at *
      omega
    · unfold barrier
      omega

/-- A strict saving against every alternative without a particular edit forces a marked edit.
The mark can denote any intervention, including keeping a particular body. -/
theorem mark_required {g : System S A} {s : S} {l : Limits} {p : Route S A}
    {rank : Route S A → Nat} (uses : Route S A → Bool)
    (h : solve g s l rank = some p)
    (beats : ∀ q, admissible g s l q → uses q = false → rank p < rank q) :
    uses p = true := by
  cases he : uses p with
  | true => rfl
  | false => exact False.elim (Nat.lt_irrefl _ (beats p (optimal h).1 he))

/-- Remove every route with a chosen intervention, then re-optimise. -/
def avoid (g : System S A) (s : S) (l : Limits) (rank : Route S A → Nat)
    (mark : Route S A → Bool) :=
  pick rank ((candidates g s l).filter fun q => !(mark q))

/-- Exact necessity test, including ties. The left side includes infeasible ablations. -/
theorem required_iff {g : System S A} {s : S} {l : Limits} {p : Route S A}
    {rank : Route S A → Nat} (mark : Route S A → Bool)
    (h : solve g s l rank = some p) :
    (∀ q, avoid g s l rank mark = some q → rank p < rank q) ↔
    ∀ r, admissible g s l r → rank r = rank p → mark r = true := by
  obtain ⟨_, opt⟩ := optimal h
  constructor
  · intro gap r hr he
    apply Classical.byContradiction
    intro hh
    have hm : r ∈ (candidates g s l).filter (fun q => !(mark q)) :=
      List.mem_filter.mpr ⟨candidates_iff.mpr hr, by simp [hh]⟩
    cases ha : avoid g s l rank mark with
    | none =>
      have empty := pick_none.mp ha
      simp [empty] at hm
    | some q =>
      have le := (pick_best ha).2 r hm
      have lt := gap q ha
      omega
  · intro all q hq
    obtain ⟨hm, hn⟩ := List.mem_filter.mp (pick_best hq).1
    have aq := candidates_iff.mp hm
    have le := opt q aq
    apply Classical.byContradiction
    intro hng
    have yes := all q aq (by omega)
    simp [yes] at hn

/-- Finite observations alone cannot distinguish futures with disjoint optimal sets. -/
theorem indistinguishable {D World Choice : Type} (observe : World → D)
    (ok : World → Choice → Prop) (u v : World)
    (same : observe u = observe v) (disjoint : ∀ c, ok u c → ¬ok v c) :
    ¬∃ policy : D → Choice, ∀ w, ok w (policy (observe w)) := by
  rintro ⟨policy, hp⟩
  have hu := hp u
  rw [same] at hu
  exact disjoint _ hu (hp v)

end Wormhole
