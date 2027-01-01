import Capacity
import Clock

/- How does the choice of a reference language change the minimum
   workload for the uncalibrated two-reading problem? -/
namespace NativeMinimum
open Attribution NativeCapacity NativeClock

def excess (ref : ISA) (p : Setting) (m : ISA) := run ref p - run m p

def works (ref : ISA) (p q : Setting) (r : Nat) :=
  CanTell (fun m (y : Int × Int) =>
    Raw (excess ref p m) (excess ref q m) r y.1 y.2) id

def delta (ref : ISA) (p q : Setting) (m : ISA) :=
  excess ref p m - excess ref q m

private theorem flip {a b r : Int} (h : Distinct a b r) : Distinct b a r := h.symm

theorem check (ref : ISA) (p q : Setting) (r : Nat) :
    works ref p q r ↔
      Distinct (delta ref p q .forward) (delta ref p q .backward) r ∧
      Distinct (delta ref p q .forward) (delta ref p q .both) r ∧
      Distinct (delta ref p q .backward) (delta ref p q .both) r := by
  unfold works
  rw [clock_iff id (excess ref p) (excess ref q) r (by omega)]
  constructor
  · intro h
    exact ⟨h .forward .backward (by decide), h .forward .both (by decide),
      h .backward .both (by decide)⟩
  · rintro ⟨a,b,c⟩ u v ne
    cases u <;> cases v <;> first
      | exact False.elim (ne rfl)
      | exact a
      | exact b
      | exact c
      | exact flip a
      | exact flip b
      | exact flip c

/-- Lower bound permits unequal sizes and hence also covers equal batches.
    Only absolute workload counts are used, with no restriction on mixtures. -/
theorem lower (ref : ISA) (p q : Setting) (r : Nat) (ok : works ref p q r) :
    (if ref = .both then 1 else 3) * (2*r+1) ≤ max (size p) (size q) := by
  have h := (check ref p q r).mp ok
  cases ref <;> simp only [Distinct, delta, excess, run] at h <;>
    simp [size] <;> omega

def witness (ref : ISA) (k : Nat) : Setting × Setting :=
  match ref with
  | .forward => (⟨2*k,k,0⟩,⟨0,0,3*k⟩)
  | .backward => (⟨k,2*k,0⟩,⟨0,0,3*k⟩)
  | .both => (⟨k,0,0⟩,⟨0,k,0⟩)

theorem upper (ref : ISA) (r : Nat) :
    let pair := witness ref (2*r+1)
    let n := (if ref = .both then 1 else 3) * (2*r+1)
    size pair.1 = n ∧ size pair.2 = n ∧ works ref pair.1 pair.2 r := by
  cases ref <;> simp [witness, size, check, Distinct, delta, excess, run] <;> omega

#print axioms check
#print axioms lower
#print axioms upper
end NativeMinimum
