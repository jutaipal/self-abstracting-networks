/- Bit costs are charged at rational price w/v in units of 121*MSE.
The denominator v is positive in the application. The 8-bit barrier
is justified for the explicit edit graph by enumeration and in the report. -/
import Std

namespace Landscape

/-- Extra bits are charged only for private information still needed at
deployment. The shortcut itself need not change the deployed code. -/
theorem deployed_gain (w v extra : Nat) :
    (17+extra)*w < 6*w + 4*v ↔ (11+extra)*w < 4*v := by
  simp only [Nat.add_mul]
  omega

/-- Given the peak prices in the example, find exactly the case in which
a shortcut permits strict improvement within a temporary allowance, while
a single-edit route cannot pass the two-slot intermediate. -/
theorem shortcut_window (w v extra allowance : Nat) :
    ((17+extra)*w < 6*w + 4*v ∧
     (17+extra)*w ≤ 6*w + 4*v + allowance ∧
     6*w + 4*v + allowance < 14*w + 4*v) ↔
    ((11+extra)*w < 4*v ∧ allowance < 8*w) := by
  simp only [Nat.add_mul]
  omega

/-- Mixture example using the observed 256 paired follow-up worlds per regime.
a and m are mixture weights. fee is in confirmed-recovery units multiplied
by 256 times total mixture mass. These counts are data, not universal constants. -/
theorem soft_fee (a m fee : Nat) :
    187*a + 189*m + fee < 229*a + 174*m ↔ 15*m + fee < 42*a := by omega

end Landscape
