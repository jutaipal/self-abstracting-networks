import Std

/-! A finite hidden population. Multiplicity represents positive rational
weight. Rates are positive integers on a common denominator Q. No ordering,
component count, tree, containment or hidden membership is observed. -/
namespace Recovery
variable {I U : Type}

def mass (p : U → Bool) (us : List U) := (us.filter p).length
def meet (p q : U → Bool) : U → Bool := fun u => p u && q u

theorem subset_count (p q : U → Bool) (us : List U) :
    mass (meet p q) us ≤ mass p us ∧
    (mass (meet p q) us = mass p us ↔ ∀ u ∈ us, p u = true → q u = true) := by
  induction us with
  | nil => simp [mass]
  | cons a us ih =>
    cases hp : p a <;> cases hq : q a <;>
      simp only [mass, meet, List.filter_cons, hp, hq, List.length_cons] at ih ⊢ <;>
      simp [hp,hq,ih.2] <;> omega

theorem empty_count (p : U → Bool) (us : List U) :
    mass p us = 0 ↔ ∀ u ∈ us, p u = false := by
  induction us with
  | nil => simp [mass]
  | cons a us ih =>
    cases hp : p a <;> simp [mass, hp] at *

structure Model (I U : Type) where
  atoms : List U
  hit : I → U → Bool
  Q : Nat
  q : I → Nat
  valid : ∀ i, 0 < q i ∧ q i ≤ Q
  active : ∀ i, 0 < mass (hit i) atoms

structure Record (I : Type) where
  single : I → Nat
  pair : I → I → Nat

namespace Model
variable (m : Model I U)

def w (i : I) := mass (m.hit i) m.atoms
def cross (i j : I) := mass (meet (m.hit i) (m.hit j)) m.atoms

/-- Expected gains in common units. Each trial's independent successes
are OR-ed. On the intersection subtract one double hit. -/
def obs : Record I where
  single i := m.Q * m.q i * m.w i
  pair i j := m.Q * m.q i * m.w i + m.Q * m.q j * m.w j -
              m.q i * m.q j * m.cross i j

def inside (i j : I) := ∀ u ∈ m.atoms, m.hit i u = true → m.hit j u = true
def apart (i j : I) := ∀ u ∈ m.atoms, (m.hit i u && m.hit j u) = false

end Model

def loss (r : Record I) (i j : I) := r.single i + r.single j - r.pair i j
def includes (r : Record I) (i j : I) :=
  r.single j * loss r i j = r.single i * loss r j j

variable (m : Model I U)

theorem redundancy (i j : I) :
    loss m.obs i j = m.q i * m.q j * m.cross i j := by
  have sub : m.cross i j ≤ m.w i := (subset_count _ _ _).1
  have le : m.q i * m.q j ≤ m.Q * m.q i := by
    rw [Nat.mul_comm (m.q i)]
    exact Nat.mul_le_mul_right _ (m.valid j).2
  have := Nat.mul_le_mul le sub
  simp only [loss, Model.obs]
  omega

theorem self_hit (i : I) : m.cross i i = m.w i :=
  (subset_count _ _ _).2.mpr (by simp)

theorem single_pos (i : I) : 0 < m.obs.single i :=
  Nat.mul_pos (Nat.mul_pos (Nat.lt_of_lt_of_le (m.valid i).1 (m.valid i).2)
    (m.valid i).1) (m.active i)

/-- The repeat loss divided by the single gain gives success probability. -/
theorem calibration (i : I) :
    loss m.obs i i * m.Q = m.obs.single i * m.q i := by
  rw [redundancy, self_hit]
  simp only [Model.obs]
  ac_rfl

theorem normalized_mass (i : I) :
    m.obs.single i * m.obs.single i = loss m.obs i i * (m.Q * m.Q * m.w i) := by
  rw [redundancy, self_hit]
  simp only [Model.obs]
  ac_rfl

theorem recover (i j : I) : includes m.obs i j ↔ m.inside i j := by
  unfold includes
  rw [redundancy, redundancy, self_hit]
  let k := m.Q * m.q j * m.w j * (m.q i * m.q j)
  have pos : 0 < k :=
    Nat.mul_pos (single_pos m j) (Nat.mul_pos (m.valid i).1 (m.valid j).1)
  have hl : m.obs.single j * (m.q i * m.q j * m.cross i j) = k * m.cross i j := by
    simp only [Model.obs, k]; ac_rfl
  have hr : m.obs.single i * (m.q j * m.q j * m.w j) = k * m.w i := by
    simp only [Model.obs, k]; ac_rfl
  rw [hl, hr]
  have he : m.cross i j = m.w i ↔ m.inside i j := (subset_count _ _ _).2
  rw [← he]
  exact ⟨fun e => Nat.eq_of_mul_eq_mul_left pos e, fun e => by rw [e]⟩

theorem disjoint (i j : I) : loss m.obs i j = 0 ↔ m.apart i j := by
  rw [redundancy]
  have he : m.cross i j = 0 ↔ m.apart i j := empty_count _ _
  rw [← he]
  have h := Nat.mul_pos (m.valid i).1 (m.valid j).1
  constructor
  · intro e
    exact Nat.eq_of_mul_eq_mul_left h (e.trans (Nat.mul_zero _).symm)
  · intro e
    rw [e,Nat.mul_zero]

/-- A boundary edge joins a maximal strict sub-footprint to its parent.
Equivalent handles are retained as ties. No names for the parts are needed. -/
def strict (r : I → I → Prop) (i j : I) := r i j ∧ ¬ r j i
def edge (r : I → I → Prop) (i j : I) :=
  strict r i j ∧ ¬ ∃ k, strict r i k ∧ strict r k j

theorem boundary :
    edge (includes m.obs) = edge m.inside := by
  have rel : includes m.obs = m.inside :=
    funext fun i => funext fun j => propext (recover m i j)
  rw [rel]

/-- Even worlds with different atoms and rate denominators agree on all
these boundaries if they give identical singleton and pair records. -/
theorem determined {V : Type} (n : Model I V) (e : m.obs = n.obs) :
    edge m.inside = edge n.inside := by
  rw [← boundary m, ← boundary n, e]

/-- A last merge is above at least two incomparable direct inputs and
has no further merge strictly above it. Unary later copies need not be
declared or removed in advance. -/
def fork (r : I → I → Prop) (j : I) :=
  ∃ a b, edge r a j ∧ edge r b j ∧ ¬ r a b ∧ ¬ r b a
def lastMerge (r : I → I → Prop) (j : I) :=
  fork r j ∧ ¬ ∃ k, strict r j k ∧ fork r k
def cut (r : I → I → Prop) (i j : I) := edge r i j ∧ lastMerge r j

theorem recover_cut :
    cut (includes m.obs) = cut m.inside := by
  have h : includes m.obs = m.inside :=
    funext fun i => funext fun j => propext (recover m i j)
  rw [h]

/- Two worlds on the same buttons. The parent reaches both atoms but
succeeds only 2/8 of the time. The child reaches one and succeeds 4/8. -/
def flip (parent : Bool) : Model Bool Bool where
  atoms := [false,true]
  hit i a := (i == parent) || !a
  Q := 8
  q i := if i == parent then 2 else 4
  valid := by intro i; cases i <;> cases parent <;> decide
  active := by intro i; cases i <;> cases parent <;> decide

theorem no_retries :
    (∀ i, (flip true).obs.single i = (flip false).obs.single i) ∧
    (∀ i j, i ≠ j → (flip true).obs.pair i j = (flip false).obs.pair i j) ∧
    (flip true).obs.pair true true ≠ (flip false).obs.pair true true ∧
    edge (flip true).inside false true ∧ edge (flip false).inside true false := by
  have lift (p : Bool) : edge (flip p).inside (!p) p := by
    rw [← boundary]
    constructor
    · cases p <;> constructor <;> unfold includes <;> decide
    · rintro ⟨k,h,g⟩
      cases p <;> cases k <;> first | exact h.2 h.1 | exact g.2 g.1
  refine ⟨?_,?_,by decide,lift true,lift false⟩
  · intro i; cases i <;> decide
  · intro i j h; cases i <;> cases j <;> first | contradiction | decide

#print axioms subset_count
#print axioms empty_count
#print axioms redundancy
#print axioms self_hit
#print axioms single_pos
#print axioms calibration
#print axioms normalized_mass
#print axioms recover
#print axioms disjoint
#print axioms boundary
#print axioms determined
#print axioms recover_cut
#print axioms no_retries
end Recovery
