/- Independent unary responses on each action and field.
   A state query returns all field values under all actions. -/
namespace UrHASA.Effects
set_option autoImplicit false

variable {A K : Type}

abbrev Model (A K : Type) := A → K → Bool → Bool

def agree (batch : (K → Bool) → Prop) (f g : Model A K) : Prop :=
  ∀ q, batch q → ∀ a j, f a j (q j) = g a j (q j)

def identifies (A : Type) (batch : (K → Bool) → Prop) : Prop :=
  ∀ f g : Model A K, agree batch f g → f = g

theorem coverage_iff [Nonempty A] (batch : (K → Bool) → Prop) :
    identifies A batch ↔ ∀ j b, ∃ q, batch q ∧ q j = b := by
  classical
  constructor
  · intro h j b
    apply Classical.byContradiction
    intro missing
    let f : Model A K := fun _ _ _ => false
    let g : Model A K := fun _ i x => decide (i = j ∧ x = b)
    have eq : f = g := by
      apply h
      intro q hq a i
      have hn : ¬(i = j ∧ q i = b) := by
        rintro ⟨rfl,hi⟩
        exact missing ⟨q,hq,hi⟩
      exact (decide_eq_false hn).symm
    obtain ⟨a⟩ := (inferInstance : Nonempty A)
    have bad := congrArg (fun t : Model A K => t a j b) eq
    simp [f,g] at bad
  · intro h f g he
    funext a j b
    obtain ⟨q,hq,e⟩ := h j b
    rw [← e]
    exact he q hq a j

theorem two_suffice [Nonempty A] :
    identifies A (fun q : K → Bool => ∃ b, q = fun _ => b) := by
  apply (coverage_iff _).mpr
  exact fun _ b => ⟨fun _ => b,⟨b,rfl⟩,rfl⟩

theorem one_fails [Nonempty A] [Nonempty K] (q : K → Bool) :
    ¬identifies A (fun s => s = q) := by
  intro h
  obtain ⟨j⟩ := (inferInstance : Nonempty K)
  obtain ⟨s,rfl,hb⟩ := (coverage_iff _).mp h j (!(q j))
  exact (Bool.not_eq_self _).mp hb.symm

/-- A sensor of unknown polarity leaves complementary output laws aliased. -/
theorem sensor_ambiguity (f : Model A K) (q : K → Bool) (a : A) (j : K) :
    f a j (q j) = !((fun (i : A) (k : K) (x : Bool) => !(f i k x)) a j (q j)) := by
  simp

end UrHASA.Effects
