import Std

/-! Relocating a fresh draw before an unobserved boundary. -/
namespace Boundary

inductive Stage where | inA | inB | inLink deriving DecidableEq
variable {A B C Y : Type}

/-- A draw may arrive after the nominal replay point in a component.
At the two enlarged interfaces the combiner is deterministic. -/
def viaA (f : A → B → C → Y) (ac : A × C) (b : B) := f ac.1 b ac.2
def viaB (f : A → B → C → Y) (a : A) (bc : B × C) := f a bc.1 bc.2

def run (f : A → B → C → Y) (stage : Stage) (a : A) (b : B) (c : C) :=
  match stage with
  | .inA => viaA f (a,c) b
  | .inB => viaB f a (b,c)
  | .inLink => f a b c

theorem same_map (f : A → B → C → Y) (stage : Stage) : run f stage = f := by
  cases stage <;> rfl

/-- Even an observer with the whole map from settings and draws to outputs
cannot label all three realizations. Every downstream readout of that map
(including a repeated reading of a finished output) inherits the obstruction. -/
theorem no_location {R : Type} (f : A → B → C → Y)
    (read : (A → B → C → Y) → R) :
    ¬ ∃ decode : R → Stage, ∀ stage, decode (read (run f stage)) = stage := by
  rintro ⟨d,h⟩
  have a := h .inA
  have b := h .inLink
  rw [same_map] at a b
  exact (by decide : Stage.inA ≠ Stage.inLink) (a.symm.trans b)

/-- Stronger controls, each freezing the COMPLETE output of one component.
Signal values a and b already agree in the pair. With an internal draw only
the corresponding late checkpoint reuses it. A link draw remains fresh. -/
def second (f : A → B → C → Y) (stage : Stage) (holdA holdB : Bool)
    (a : A) (b : B) (c d : C) :=
  match stage with
  | .inA => f a b (if holdA then c else d)
  | .inB => f a b (if holdB then c else d)
  | .inLink => f a b d

def different (f : A → B → C → Y) (stage : Stage) (x y : Bool) :=
  ∃ a b c d, f a b c ≠ second f stage x y a b c d

/-- Within this three-placement family the extra controls identify location
if and only if the draw can affect some accessible answer. -/
theorem location_iff (f : A → B → C → Y) :
    (∀ s t, (∀ x y, different f s x y ↔ different f t x y) → s = t) ↔
    ∃ a b c d, f a b c ≠ f a b d := by
  constructor
  · intro distinguish
    apply Classical.byContradiction
    intro none
    have no (s : Stage) (x y : Bool) : ¬ different f s x y := by
      rintro ⟨a,b,c,d,h⟩
      cases s <;> cases x <;> cases y <;> simp [second] at h <;>
        exact none ⟨a,b,c,d,h⟩
    have eq := distinguish .inA .inB (fun x y =>
      ⟨fun h => False.elim (no _ _ _ h), fun h => False.elim (no _ _ _ h)⟩)
    contradiction
  · intro varies
    have testA (s : Stage) : different f s true false ↔ s ≠ .inA := by
      cases s <;> simp [different,second] <;> exact varies
    have testB (s : Stage) : different f s false true ↔ s ≠ .inB := by
      cases s <;> simp [different,second] <;> exact varies
    intro s t h
    have a := (testA s).symm.trans ((h true false).trans (testA t))
    have b := (testB s).symm.trans ((h false true).trans (testB t))
    cases s <;> cases t <;> simp_all

#print axioms same_map
#print axioms no_location
#print axioms location_iff
end Boundary
