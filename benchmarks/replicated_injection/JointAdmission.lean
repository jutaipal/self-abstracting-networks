import Std

/-!
Finite deterministic part of the joint prediction-change certificate.

Use integers with common denominators cleared. For integer labels scaled by
D, multiply both the baseline residual and all mixed predictions by the
same D. An edit with rational gate k/D enters as k copies of its unscaled
column. All inner product bounds must use the corresponding common units.
The probabilistic event supplying these bounds is an explicit premise.
-/
namespace JointAdmission
variable {I J : Type}

def dot : List I → (I → Int) → (I → Int) → Int
  | [], _, _ => 0
  | i :: is, a, b => a i * b i + dot is a b

def sq (rows : List I) (x : I → Int) := dot rows x x

/-- The same edit may occur more than once. No orthogonality assumption. -/
def mixture (col : J → I → Int) : List (J × Nat) → I → Int
  | [], _ => 0
  | (j,w) :: rest, i => (w : Int) * col j i + mixture col rest i

def weighted (score : J → Int) : List (J × Nat) → Int
  | [] => 0
  | (j,w) :: rest => (w : Int) * score j + weighted score rest

theorem distribute (rows : List I) (r a b : I → Int) (w : Int) :
    dot rows r (fun i => w * a i + b i) =
    w * dot rows r a + dot rows r b := by
  induction rows with
  | nil => simp [dot]
  | cons i rows ih =>
    simp only [dot, ih, Int.mul_add, ← Int.mul_assoc, Int.mul_comm (r i) w]
    omega

theorem expand (rows : List I) (r : I → Int) (col : J → I → Int)
    (chosen : List (J × Nat)) :
    dot rows r (mixture col chosen) =
    weighted (fun j => dot rows r (col j)) chosen := by
  induction chosen with
  | nil =>
    induction rows with
    | nil => rfl
    | cons i rows ih =>
      change r i * 0 + dot rows r (mixture col []) = _
      rw [ih]
      simp [weighted]
  | cons jw tail ih =>
    obtain ⟨j,w⟩ := jw
    change dot rows r (fun i => (w : Int) * col j i + mixture col tail i) = _
    rw [distribute, ih]
    rfl

theorem nonnegative_combination (lo hi : J → Int) (h : ∀ j, lo j ≤ hi j)
    (chosen : List (J × Nat)) : weighted lo chosen ≤ weighted hi chosen := by
  induction chosen with
  | nil => exact Int.le_refl _
  | cons jw tail ih =>
    obtain ⟨j,w⟩ := jw
    simp only [weighted]
    exact Int.add_le_add (Int.mul_le_mul_of_nonneg_left (h j) (Int.ofNat_nonneg w)) ih

theorem change_of_loss (rows : List I) (r step : I → Int) :
    sq rows r - sq rows (fun i => r i - step i) =
    2 * dot rows r step - sq rows step := by
  unfold sq
  induction rows with
  | nil => simp [dot]
  | cons i rows ih =>
    simp only [dot, Int.sub_mul, Int.mul_sub, Int.mul_comm (step i) (r i)]
    omega

def certificate (rows : List I) (col : J → I → Int)
    (lo : J → Int) (chosen : List (J × Nat)) :=
  2 * weighted lo chosen - sq rows (mixture col chosen)

/-- A single simultaneous event suffices for EVERY nonnegative mixture.
The chosen list and its weights may depend on the bounds themselves. -/
theorem uniform_certificate (rows : List I) (r : I → Int) (col : J → I → Int)
    (lo : J → Int) (valid : ∀ j, lo j ≤ dot rows r (col j)) :
    ∀ chosen, certificate rows col lo chosen ≤
      sq rows r - sq rows (fun i => r i - mixture col chosen i) := by
  intro chosen
  unfold certificate
  rw [change_of_loss, expand]
  have h := nonnegative_combination lo _ valid chosen
  omega

theorem refit_improves (rows : List I) (r : I → Int) (col : J → I → Int)
    (lo : J → Int) (valid : ∀ j, lo j ≤ dot rows r (col j))
    (first final : List (J × Nat))
    (positive : 0 < certificate rows col lo first)
    (reserve : certificate rows col lo first ≤ 10 * certificate rows col lo final) :
    sq rows (fun i => r i - mixture col final i) < sq rows r := by
  have := uniform_certificate rows r col lo valid final
  omega

theorem rollback (rows : List I) (r : I → Int) (col : J → I → Int) :
    sq rows (fun i => r i - mixture col [] i) = sq rows r := by
  simp [mixture]

/-- Both changes alone lower error, yet their sum is worse than rollback. -/
theorem duplicate_harm :
    let r : Unit → Int := fun _ => 3
    let c : Bool → Unit → Int := fun _ _ => 4
    let loss := fun (s : List (Bool × Nat)) => sq [()] (fun i => r i - mixture c s i)
    loss [(true,1)] < loss [] ∧ loss [(false,1)] < loss [] ∧
    loss [] < loss [(true,1),(false,1)] := by decide

/-- Interpolating at a nonlinear interior site differs from mixing outputs.
At h=0 with edit 2, half the edited output is 2 but the half-step gives 1. -/
theorem nonlinear_gate :
    (0+1 : Int)*(0+1) * 2 ≠ (0+2)*(0+2) := by decide

theorem energy_nonnegative (rows : List I) (f : I → Int) : 0 ≤ sq rows f := by
  unfold sq
  induction rows with
  | nil => exact Int.le_refl _
  | cons i rows ih =>
    rw [dot]
    have hi : 0 ≤ f i * f i := by
      by_cases h : 0 ≤ f i
      · exact Int.mul_nonneg h h
      · have hn : 0 ≤ -f i := by omega
        simpa using Int.mul_nonneg hn hn
    omega

/-- A shared structure with an unidentified new sign cannot guarantee gain. -/
theorem cold_sign (rows : List I) (truth guess : I → Int) :
    sq rows truth ≤ sq rows (fun i => truth i - guess i) ∨
    sq rows truth ≤ sq rows (fun i => truth i + guess i) := by
  have balance : sq rows (fun i => truth i - guess i) +
      sq rows (fun i => truth i + guess i) = 2 * sq rows truth + 2 * sq rows guess := by
    unfold sq
    induction rows with
    | nil => simp [dot]
    | cons i rows ih =>
      simp only [dot, Int.sub_mul, Int.mul_sub, Int.add_mul, Int.mul_add]
      omega
  have := energy_nonnegative rows guess
  omega

#print axioms uniform_certificate
#print axioms refit_improves
#print axioms rollback
#print axioms duplicate_harm
#print axioms nonlinear_gate
#print axioms cold_sign
end JointAdmission
