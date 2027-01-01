import Std

/- Integer coefficients in arbitrary fixed units. Observations on edge (i,j)
   are sums of source and detector responses to the same perturbation. -/
namespace Crossing

variable {S D : Type}

def Agree (E : S → D → Prop) (a a' : S → Int) (b b' : D → Int) : Prop :=
  ∀ i j, E i j → a i + b j = a' i + b' j

/-- Fixed pairings allow an arbitrary separate transfer on each pair. -/
theorem fixed (a b q : S → Int) :
    Agree (fun i j => i = j) a (fun i => a i + q i) b (fun i => b i - q i) := by
  intro i j h
  change i = j at h
  subst j
  change a i + b i = (a i + q i) + (b i - q i)
  omega

/-- Entirely source and entirely detector mechanisms can agree on all fixed pairs. -/
theorem ambiguous (a : S → Int) :
    Agree (fun i j => i = j) a (fun _ => 0) (fun _ => 0) a := by
  intro i j h
  change i = j at h
  subst j
  omega

inductive Linked (E : S → D → Prop) (root : S) : S → Prop where
  | here : Linked E root root
  | step {i k : S} {j : D} :
      Linked E root i → E i j → E k j → Linked E root k

/-- Every source reachable via shared detectors inherits the same offset. -/
theorem propagate {E : S → D → Prop} {a a' : S → Int} {b b' : D → Int}
    (eqn : Agree E a a' b b') {root i : S} (path : Linked E root i) :
    a' i - a i = a' root - a root := by
  induction path with
  | here => rfl
  | @step i k j _ first second ih =>
    have h := eqn i j first
    have g := eqn k j second
    omega

/-- With all sources connected and detectors observed, exactly one common
    additive offset remains. This includes the converse, even on unseen pairs. -/
theorem connected {E : S → D → Prop} (root : S)
    (reach : ∀ i, Linked E root i) (seen : ∀ j, ∃ i, E i j)
    (a a' : S → Int) (b b' : D → Int) :
    Agree E a a' b b' ↔
    ∃ c : Int, (∀ i, a' i = a i + c) ∧ (∀ j, b' j = b j - c) := by
  constructor
  · intro h
    refine ⟨a' root - a root, ?_, ?_⟩
    · intro i
      have hi := propagate h (reach i)
      omega
    · intro j
      obtain ⟨i,hij⟩ := seen j
      have hi := propagate h (reach i)
      have e := h i j hij
      omega
  · rintro ⟨c,ha,hb⟩ i j _
    rw [ha i, hb j]
    omega

theorem anchored {E : S → D → Prop} (root : S)
    (reach : ∀ i, Linked E root i) (seen : ∀ j, ∃ i, E i j)
    {a a' : S → Int} {b b' : D → Int}
    (h : Agree E a a' b b') (anchor : a root = a' root) :
    a = a' ∧ b = b' := by
  obtain ⟨c,ha,hb⟩ := (connected root reach seen a a' b b').mp h
  have h0 := ha root
  have hc : c = 0 := by omega
  subst c
  exact ⟨funext (fun i => by simpa using (ha i).symm),
         funext (fun j => by simpa using (hb j).symm)⟩

#print axioms fixed
#print axioms ambiguous
#print axioms propagate
#print axioms connected
#print axioms anchored
end Crossing
