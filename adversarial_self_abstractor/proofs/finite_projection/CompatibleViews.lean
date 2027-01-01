/-
Two deterministic descriptions of the same system.
R is an independently fixed relation of jointly possible observations.
Every member of R must be realized. The model is an abstraction,
not a formalization of general relativity or quantum field theory.
-/
namespace CompatibleViews
variable {A B : Type}

def closed (R : A → B → Prop) (f : A → A) (g : B → B) : Prop :=
  ∀ a b, R a b → R (f a) (g b)

/-- An underlying state is allowed to carry additional hidden variables. -/
def shared (R : A → B → Prop) (f : A → A) (g : B → B) : Prop :=
  ∃ (S : Type) (x : S → A) (y : S → B) (step : S → S),
    (∀ s, R (x s) (y s)) ∧
    (∀ a b, R a b → ∃ s, x s = a ∧ y s = b) ∧
    (∀ s, x (step s) = f (x s)) ∧
    (∀ s, y (step s) = g (y s))

/-- Existence depends only on closure of the observed relation.
    The constructive witness stores the pair and runs both updates. -/
theorem shared_iff (R : A → B → Prop) (f : A → A) (g : B → B) :
    shared R f g ↔ closed R f g := by
  constructor
  · rintro ⟨S,x,y,step,valid,full,hx,hy⟩ a b hab
    obtain ⟨s,ex,ey⟩ := full a b hab
    have h := valid (step s)
    rw [hx,hy,ex,ey] at h
    exact h
  · intro h
    let S := {p : A × B // R p.1 p.2}
    refine ⟨S, fun s => s.val.1, fun s => s.val.2,
      fun s => ⟨(f s.val.1,g s.val.2),h _ _ s.property⟩, ?_, ?_, ?_, ?_⟩
    · exact fun s => s.property
    · exact fun a b hab => ⟨⟨(a,b),hab⟩,rfl,rfl⟩
    · exact fun _ => rfl
    · exact fun _ => rfl

/-- With no constraint on joint observations, a shared description always exists. -/
theorem unrestricted (f : A → A) (g : B → B) :
    shared (fun _ _ => True) f g :=
  (shared_iff _ _ _).mpr (fun _ _ _ => True.intro)

/-- If both views claim to report the very same state, compatibility
    becomes pointwise agreement. -/
theorem same_observable (f g : A → A) :
    shared Eq f g ↔ ∀ x, f x = g x := by
  rw [shared_iff]
  constructor
  · exact fun h x => h x x rfl
  · rintro h a b rfl
    exact h a

/-- The same pair of update rules passes or fails depending on which
    pairs of states the physical measurement model admits. -/
theorem overlap_matters :
    shared (fun _ _ => True) Bool.not (id : Bool → Bool) ∧
    ¬ shared Eq Bool.not (id : Bool → Bool) := by
  refine ⟨unrestricted _ _, ?_⟩
  intro h
  have bad := (same_observable _ _).mp h true
  cases bad

#print axioms shared_iff
#print axioms unrestricted
#print axioms same_observable
#print axioms overlap_matters
end CompatibleViews
