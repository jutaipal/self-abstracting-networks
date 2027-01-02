import World

/- A device may pay extra whenever a particular instruction path is used.
   The same controller stays in place when instruments or spacings change.
   Even an actually null folded sham and two readouts cannot locate the cost. -/
namespace Controller
open Substrate

structure Setting where
  many : Bool
  loaded : Bool
  realArm : Bool
  sham : Bool
  swapped : Bool
  distance : Nat

def fee (q : Setting) : Nat :=
  if q.many && q.loaded && q.realArm && (!q.sham) then 1 else 0

-- A single scalar delay also consumes energy. Readouts are dependent.
def readout (ticks : Nat) : Nat × Nat :=
  (100 + 10*ticks, 50 + 3*ticks)

def driver (s : Nat) (_ : Setting) (d : Nat) :=
  (s+d, readout d)

def instrument : Step Nat Setting (Nat × Nat) :=
  charged driver (fun _ _ => 0) (fun _ q => fee q)

theorem identicalRecords (s : Nat) (p : Policy Setting (Nat × Nat)) :
    transcript (charged driver (fun _ q => fee q) (fun _ _ => 0)) s p =
    transcript instrument s p := by
  exact relocate driver (fun _ q => fee q) (fun _ _ => 0) s p

abbrev Cube := Bool → Bool → Bool → Int
def table (read : Nat × Nat → Nat) (sham swap : Bool) (dist : Nat) : Cube :=
  fun m l r => Int.ofNat (read (instrument 0 ⟨m,l,r,sham,swap,dist⟩).2)

def triple (f : Cube) :=
  f true true true - f true false true - f false true true + f false false true -
    (f true true false - f true false false - f false true false + f false false false)

-- Positive readouts. Taking the logarithm of the ratio of these two
-- products gives the additive triple difference on log readouts.
def cross (f : Cube) :=
  f true true true * f false false true * f true false false * f false true false -
  f true false true * f false true true * f true true false * f false false false

theorem bothScales (swap : Bool) (dist : Nat) :
    triple (table Prod.fst false swap dist) = 10 ∧
    cross (table Prod.fst false swap dist) = 10000000 ∧
    triple (table Prod.snd false swap dist) = 3 ∧
    cross (table Prod.snd false swap dist) = 375000 := by
  simp [triple, cross, table, instrument, charged, driver, fee, readout]

theorem shamNull (swap : Bool) (dist : Nat) :
    triple (table Prod.fst true swap dist) = 0 ∧
    cross (table Prod.fst true swap dist) = 0 ∧
    triple (table Prod.snd true swap dist) = 0 ∧
    cross (table Prod.snd true swap dist) = 0 := by
  simp [triple, cross, table, instrument, charged, driver, fee, readout]

-- If an independent calibration bounds the *unmatched* interaction,
-- any observed excess forces a contribution outside that budget.
theorem residualBound (measured intrinsic unmatched error d e : Int)
    (h : measured = intrinsic + unmatched + error)
    (a : -d ≤ unmatched ∧ unmatched ≤ d)
    (b : -e ≤ error ∧ error ≤ e) :
    measured - d - e ≤ intrinsic ∧ intrinsic ≤ measured + d + e := by
  omega

#print axioms identicalRecords
#print axioms bothScales
#print axioms shamNull
#print axioms residualBound
end Controller
