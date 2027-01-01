import Discrimination
import Panel

namespace Calibration
open Discrimination NeutronPanel

/-- Moving the mean of two start-specific offsets into the fitted common
    intercept costs at most half their difference on each good line.
    Double all ticks to avoid assuming an integral midpoint. -/
theorem midpoint (x a b u e r : Int)
    (noise : -e ≤ x ∧ x ≤ e) (start : u = a ∨ u = b)
    (calibration : -2*r ≤ a-b ∧ a-b ≤ 2*r) :
    -2*(e+r) ≤ 2*(x+u)-(a+b) ∧ 2*(x+u)-(a+b) ≤ 2*(e+r) := by
  rcases start with h|h <;> constructor <;> omega

/-- Inputs here are microhertz. -/
theorem allocation (x a b u : Int) (noise : -8000 ≤ x ∧ x ≤ 8000)
    (start : u = a ∨ u = b) (calibration : -2000 ≤ a-b ∧ a-b ≤ 2000) :
    -18000 ≤ 2*(x+u)-(a+b) ∧ 2*(x+u)-(a+b) ≤ 18000 :=
  midpoint x a b u 8000 1000 noise start calibration

/- Concrete failure with uncalibrated starting states. Work on frequency
   residuals. The null gets a scale correction -33187/10^9 and two offsets.
   The other explanation gets the rounded +0.01, 3 micrometre perturbation.
   Multiply microhertz by 10^9 to represent all predictions exactly. -/
def examplePanel : List Reading :=
  (List.range 6).map (fun i =>
    let a : Int := if i < 3 then -64061994643070 else -18795298995968
    { left := a - 33187 * baseline.getD i 0
      right := 1000000000 * signal1.getD i 0
      e := 355000000000 })

theorem only_two_separate : count examplePanel = 2 := by decide

/-- At 355 microhertz per good line, a common transcript exists if each
    model can dismiss one line and the two offsets are unrestricted. -/
theorem ambiguity : ∃ rs, Allowed examplePanel rs 1 1 := by
  apply sufficient
  rw [only_two_separate]
  decide

#print axioms midpoint
#print axioms allocation
#print axioms only_two_separate
#print axioms ambiguity
end Calibration
