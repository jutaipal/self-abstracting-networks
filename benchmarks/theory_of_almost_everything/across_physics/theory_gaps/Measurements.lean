import Std

/-!
No equations of motion. An observer assigns one number to each input label.
All intervals are closed and treated as allowances, not confidence regions.
-/
namespace Measurements

def inside (prediction center allowance : Int) : Prop :=
  center - allowance ≤ prediction ∧ prediction ≤ center + allowance

/-- An exact criterion, before specifying any measurements. -/
theorem compatible (x y r s : Int) (hr : 0 ≤ r) (hs : 0 ≤ s) :
    (∃ p, inside p x r ∧ inside p y s) ↔ x - y ≤ r + s ∧ y - x ≤ r + s := by
  unfold inside
  constructor
  · rintro ⟨p,h,g⟩
    omega
  · intro h
    exact ⟨max (x-r) (y-s), by omega⟩

/- Nine printed central values and last-digit uncertainties in milli-Hz.
A label ij denotes the ordered index pair i,j. The tolerance multiplier
is a/b. Predictions are integers in units of 1/b milli-Hz. -/
def fits (f : Nat → Int) (a b : Int) : Prop :=
  inside (f 13) (464100*b) (1200*a) ∧
  inside (f 14) (648800*b) (1600*a) ∧
  inside (f 24) (391900*b) (2100*a) ∧
  inside (f 13) (462200*b) (2500*a) ∧
  inside (f 25) (560000*b) (3100*a) ∧
  inside (f 24) (392470*b) (240*a) ∧
  inside (f 27) (866230*b) (120*a) ∧
  inside (f 16) (972842*b) (46*a) ∧
  inside (f 28) (1007294*b) (68*a)

def witness (a b : Int) : Nat → Int
  | 13 => 464100*b - 1200*a
  | 14 => 648800*b
  | 24 => 392470*b
  | 25 => 560000*b
  | 27 => 866230*b
  | 16 => 972842*b
  | 28 => 1007294*b
  | _  => 0

theorem threshold (a b : Int) (hb : 0 < b) :
    (∃ f, fits f a b) ↔ 19*b ≤ 37*a := by
  constructor
  · rintro ⟨f,h⟩
    have p := h.1
    have q := h.2.2.2.1
    unfold inside at p q
    omega
  · intro h
    refine ⟨witness a b, ?_⟩
    simp only [fits, witness, inside]
    omega

theorem one_allowance : ∃ f, fits f 1 1 :=
  (threshold 1 1 (by decide)).mpr (by decide)

theorem half_fails : ¬ ∃ f, fits f 1 2 := by
  rw [threshold 1 2 (by decide)]
  decide

#print axioms compatible
#print axioms threshold
#print axioms one_allowance
#print axioms half_fails
end Measurements
