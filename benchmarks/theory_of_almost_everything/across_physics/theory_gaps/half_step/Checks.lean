import CompositionalPhysicsClosureTheory
import Memory

namespace Checks
open CompositionalPhysicsClosure

/-- A square law with a fixed positive background and three equal increments.
    Floor binning at width three creates a nonzero third difference. -/
def click (n : Int) := 3 + bornProb (1+n)
def third (f : Int → Int) := f 3 - 3*f 2 + 3*f 1 - f 0

theorem false_triple :
    third click = 0 ∧ third (fun n => click n / 3) = -1 ∧
    click 0 / 3 > 0 := by decide

/-- A setting-dependent change at the detector is identical in these
    records to an extra physical contribution at the source. -/
def offset (extra n : Int) := if n = 3 then extra else 0
theorem hidden_triple (k : Int) :
    third (fun n => click n + offset k n) = k ∧
    (fun n => (click n + offset k n) + 2) = (fun n => click n + (2 + offset k n)) := by
  constructor
  · simp [third,click,offset,bornProb]
    <;> omega
  · funext n
    omega

/-- Arbitrary balanced preparation is not required. For the sixth-power
    echo, let P denote the count with positive intermediate bit in N trials.
    E and B count final returns with and without the phase block.
    This test accounts for errors on all three reported counts. -/
theorem margin (N P E B p e b r : Int)
    (cap : E ≤ B + max P (N-P))
    (meas : P-r ≤ p ∧ p ≤ P+r ∧ E-r ≤ e ∧ e ≤ E+r ∧ B-r ≤ b ∧ b ≤ B+r) :
    e-b ≤ max p (N-p) + 3*r := by omega

/-- The phase contrast is insensitive to all separate row and column
    shifts. A nearest distance by itself cannot specify this interaction. -/
def mixed (a b c d : Int) := a-b-c+d
theorem cancel (a b c d x y u v : Int) :
    mixed (a+x+u) (b+x+v) (c+y+u) (d+y+v) = mixed a b c d := by
  unfold mixed
  omega

#print axioms false_triple
#print axioms hidden_triple
#print axioms margin
#print axioms cancel
end Checks
