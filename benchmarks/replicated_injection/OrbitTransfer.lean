import SymmetricTransfer

/-!
Prediction under an unknown orientation. The worlds may repeat, so rational
weights can be cleared by repetition. The mean need only be integral in
the chosen common units. The theorem is pointwise and can be summed over
nodes. Only the finite moment statement is formalised here.
-/
namespace OrbitTransfer
open JointAdmission
variable {I : Type}

def total : List I → (I → Int) → Int
  | [], _ => 0
  | i :: rest, f => f i + total rest f

def loss (rows : List I) (y : I → Int) (a : Int) : Int :=
  sq rows (fun i => y i - a)

/-- Generalised bias/variance identity with an arbitrary centre. -/
theorem shift (rows : List I) (y : I → Int) (a b : Int) :
    loss rows y b = loss rows y a +
      (rows.length : Int) * ((a-b)*(a-b)) +
      2 * (total rows (fun i => y i - a) * (a-b)) := by
  unfold loss sq
  induction rows with
  | nil => simp [dot, total]
  | cons i rows ih =>
    have pt : (y i - b)*(y i - b) = (y i - a)*(y i - a) +
        (a-b)*(a-b) + 2*((y i-a)*(a-b)) := by
      have e : y i-b = (y i-a) + (a-b) := by omega
      rw [e, Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm (a-b) (y i-a)]
      omega
    simp only [dot, total, List.length_cons, Int.natCast_add, Int.natCast_one,
               Int.add_mul, Int.one_mul] at ih ⊢
    omega

theorem mean_loss (rows : List I) (y : I → Int) (a b : Int)
    (h : total rows (fun i => y i-a) = 0) :
    loss rows y b = loss rows y a + (rows.length : Int) * ((a-b)*(a-b)) := by
  rw [shift rows y a b, h]
  simp

theorem mean_minimises (rows : List I) (y : I → Int) (a b : Int)
    (h : total rows (fun i => y i-a) = 0) :
    loss rows y a ≤ loss rows y b := by
  rw [mean_loss rows y a b h]
  have self : 0 ≤ (a-b)*(a-b) := by
    simpa [sq, dot] using energy_nonnegative [a-b] (fun x => x)
  have nonneg := Int.mul_nonneg (Int.ofNat_nonneg rows.length) self
  omega

/-- Balanced coordinate worlds model the first two moments of a unit
direction. Taking the square *after* each injection leaves its second moment. -/
def axes : List I → (I → Int) → Int → Int → Int
  | [], _, _, _ => 0
  | i :: rest, z, h, a =>
    ((h+z i)*(h+z i)-a) + ((h-z i)*(h-z i)-a) + axes rest z h a

theorem axis_centre (rows : List I) (z : I → Int) (h a : Int) :
    axes rows z h a = 2 * ((rows.length : Int) * (h*h-a) + sq rows z) := by
  unfold sq
  induction rows with
  | nil => simp [axes, dot]
  | cons i rows ih =>
    have point := pre_square h (z i)
    rw [Int.add_mul h (z i)] at point
    simp only [axes, dot, List.length_cons, Int.natCast_add, Int.natCast_one, Int.add_mul,
               Int.one_mul, ih]
    omega

theorem moment_suffices (rows : List I) (z : I → Int) (h energy : Int)
    (hE : sq rows z = (rows.length : Int) * energy) :
    axes rows z h (h*h+energy) = 0 := by
  rw [axis_centre, hE]
  have eq : h*h-(h*h+energy) = -energy := by omega
  rw [eq, Int.mul_neg]
  omega

def outputs : List I → (I → Int) → Int → List Int
  | [], _, _ => []
  | i :: rest, z, h => (h+z i)*(h+z i) :: (h-z i)*(h-z i) :: outputs rest z h

theorem axes_total (rows : List I) (z : I → Int) (h a : Int) :
    total (outputs rows z h) (fun y => y-a) = axes rows z h a := by
  induction rows with
  | nil => rfl
  | cons i rows ih => simp only [outputs, total, axes, ih, Int.add_assoc]

theorem balanced_axis_risk (rows : List I) (z : I → Int) (h energy b : Int)
    (hE : sq rows z = (rows.length : Int) * energy) :
    loss (outputs rows z h) (fun y => y) b =
    loss (outputs rows z h) (fun y => y) (h*h+energy) +
    ((outputs rows z h).length : Int) * ((h*h+energy-b)*(h*h+energy-b)) := by
  apply mean_loss
  rw [axes_total]
  exact moment_suffices rows z h energy hE

end OrbitTransfer
