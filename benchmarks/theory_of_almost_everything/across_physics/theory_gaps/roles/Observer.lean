import Walks

namespace Roles
variable {V : Type}
abbrev Menu (V : Type) := V → V → Prop
abbrev Table (V : Type) := V → V → Int

/-- A joint table of potential readings, one per available directed edge.
    Values outside the menu are immaterial. On every edge, the observer
    can err by any integral amount in the stated closed interval. -/
def Fits (E : Menu V) (r d y : Table V) : Prop :=
  ∃ p : V → Int, ∀ i j, E i j →
    p j - p i + d i j - r i j ≤ y i j ∧ y i j ≤ p j - p i + d i j + r i j

def zero : Table V := fun _ _ => 0

/-- Reversal is an algebraic subtraction of the same reading.
    It does not require a reverse physical transition. -/
def constraints (E : Menu V) (r d : Table V) : Network V := fun i j k =>
  (E i j ∧ k = d i j + 2*r i j) ∨ (E j i ∧ k = -d j i + 2*r j i)

theorem paired (E : Menu V) (r d : Table V) : Reversible (constraints E r d) := by
  rintro i j k (⟨a,_⟩|⟨a,_⟩)
  · exact ⟨_,Or.inr ⟨a,rfl⟩⟩
  · exact ⟨_,Or.inl ⟨a,rfl⟩⟩

theorem ambiguity (E : Menu V) (r d : Table V) (hr : ∀ i j, 0 ≤ r i j) :
    (∃ y, Fits E r zero y ∧ Fits E r d y) ↔ Feasible (constraints E r d) := by
  constructor
  · rintro ⟨y,⟨p,hp⟩,⟨q,hq⟩⟩
    refine ⟨fun x => p x - q x, ?_⟩
    rintro i j k (⟨a,rfl⟩|⟨a,rfl⟩)
    · have x := hp i j a
      have z := hq i j a
      unfold zero at x
      dsimp only
      omega
    · have x := hp j i a
      have z := hq j i a
      unfold zero at x
      dsimp only
      omega
  · rintro ⟨h,t⟩
    let y : Table V := fun i j => max (h j - h i - r i j) (d i j - r i j)
    refine ⟨y,⟨h,?_⟩,⟨fun _ => 0,?_⟩⟩
    · intro i j a
      have := hr i j
      have := t j i _ (Or.inr ⟨a,rfl⟩)
      unfold zero y
      omega
    · intro i j a
      have := hr i j
      have := t i j _ (Or.inl ⟨a,rfl⟩)
      dsimp only [y]
      omega

/-- One fixed rival includes all possible state potentials. The family
    D may additionally include unknown role patterns and meter offsets. -/
def Tell (E : Menu V) (r : Table V) (D : Table V → Prop) :=
  ∃ decideGraph : Table V → Bool,
    (∀ y, Fits E r zero y → decideGraph y = true) ∧
    (∀ d, D d → ∀ y, Fits E r d y → decideGraph y = false)

theorem observer_iff (E : Menu V) (r : Table V) (D : Table V → Prop)
    (vs : List V) (cover : ∀ v, v ∈ vs) (hr : ∀ i j, 0 ≤ r i j) :
    Tell E r D ↔ ∀ d, D d → Negative (constraints E r d) := by
  classical
  constructor
  · rintro ⟨f,g,h⟩ d hd
    apply Classical.byContradiction
    intro no
    have ok := (difference_criterion _ vs cover (paired E r d)).mpr no
    obtain ⟨y,a,b⟩ := (ambiguity E r d hr).mpr ok
    have clash := (g y a).symm.trans (h d hd y b)
    contradiction
  · intro tests
    refine ⟨fun y => if Fits E r zero y then true else false, ?_, ?_⟩
    · intro y a
      exact if_pos a
    · intro d hd y b
      apply if_neg
      intro a
      have ok := (ambiguity E r d hr).mp ⟨y,a,b⟩
      exact (difference_criterion _ vs cover (paired E r d)).mp ok (tests d hd)

/-- The observer can change its next command in response to every earlier
    reading. A shared admissible table still defeats any such observer. -/
inductive Policy (V : Type) where
  | answer : Bool → Policy V
  | ask : V → V → (Int → Policy V) → Policy V

def legal (E : Menu V) : Policy V → Prop
  | .answer _ => True
  | .ask i j k => E i j ∧ ∀ x, legal E (k x)

def run (y : Table V) : Policy V → Bool
  | .answer b => b
  | .ask i j k => run y (k (y i j))

theorem local_run (E : Menu V) (p : Policy V) (a b : Table V)
    (allowed : legal E p) (same : ∀ i j, E i j → a i j = b i j) :
    run a p = run b p := by
  induction p with
  | answer => rfl
  | ask i j k ih =>
    change E i j ∧ ∀ x, legal E (k x) at allowed
    rw [run,run,same i j allowed.1]
    exact ih _ (allowed.2 _)

theorem no_policy (E : Menu V) (r d : Table V) (hr : ∀ i j, 0 ≤ r i j)
    (ok : Feasible (constraints E r d)) (p : Policy V) :
    ¬ ((∀ a, Fits E r zero a → run a p = true) ∧ (∀ b, Fits E r d b → run b p = false)) := by
  obtain ⟨y,a,b⟩ := (ambiguity E r d hr).mpr ok
  intro h
  have := (h.1 y a).symm.trans (h.2 y b)
  contradiction

/-- In the earlier two-by-two experiment a state is never used in both
    roles. Every role mismatch is then an unobservable change of coordinates. -/
theorem split_roles (E : Menu V) (r : Table V) (hr : ∀ i j, 0 ≤ r i j)
    (endOnly : V → Bool) (h : ∀ i j, E i j → endOnly i = false ∧ endOnly j = true)
    (d : V → Int) : Feasible (constraints E r (fun _ j => d j)) := by
  refine ⟨fun v => if endOnly v then d v else 0, ?_⟩
  rintro i j k (⟨a,rfl⟩|⟨a,rfl⟩)
  · have := hr i j
    simp [(h i j a).1,(h i j a).2]
    omega
  · have := hr j i
    simp [(h j i a).1,(h j i a).2]
    omega

/-- A shared potential on a grid extends by linear interpolation to
    every finite subdivision. Units on the refined grid are 1/m. -/
def interpolate (p : Nat → Int) (m t : Nat) : Int :=
  ((m - t%m : Nat) : Int) * p (t/m) + (↑(t%m) : Int) * p (t/m+1)

theorem sampled (p : Nat → Int) (m : Nat) (hm : 0 < m) (i j : Nat) :
    interpolate p m (m*j) - interpolate p m (m*i) = (m : Int)*(p j - p i) := by
  simp [interpolate,Int.mul_sub]
  rw [Nat.mul_comm m i,Nat.mul_comm m j,Nat.mul_div_cancel _ hm,Nat.mul_div_cancel _ hm]

#print axioms paired
#print axioms ambiguity
#print axioms observer_iff
#print axioms local_run
#print axioms no_policy
#print axioms split_roles
#print axioms sampled
end Roles
