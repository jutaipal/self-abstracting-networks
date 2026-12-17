import Mathlib

noncomputable section

namespace SelfAbstraction.CollectiveCounterexamples

/-- The common computation is unchanged by a signed paired correction. -/
theorem parent_preserved (b d s : ℝ) :
    ((b+d*s)+(b-d*s))/2 = b := by ring

/-- The hidden correction is entirely in the contrast coordinate. -/
theorem contrast_recovered (b d s : ℝ) :
    ((b+d*s)-(b-d*s))/2 = d*s := by ring

/-- A two-point posterior on signs has its second-moment kernel
    determined by the product of its posterior means.
    Here a and b are the kernel values on equal and unequal signs. -/
theorem posterior_kernel (t a b : ℝ) :
    ((1+t)/2)^2*a + ((1-t)/2)^2*a +
      2*((1+t)/2)*((1-t)/2)*b =
      (a+b)/2 + t^2*((a-b)/2) := by ring

/-- Multiplicative second-moment factors for a bank of independent
    coordinates, given the factorization established separately. -/
theorem product_bound (m : ℕ) (k x q : ℝ)
    (hq : 0 ≤ q) (hx : 0 ≤ x) (hk : 0 ≤ k)
    (h : q ≤ Real.exp (x^2/2+k*x)) :
    q^m ≤ Real.exp ((m : ℝ)*(x^2/2+k*x)) := by
  calc
    q^m ≤ (Real.exp (x^2/2+k*x))^m := pow_le_pow_left₀ hq h m
    _ = Real.exp ((m : ℝ)*(x^2/2+k*x)) := by
      rw [← Real.exp_nat_mul]

/-- Conditional mean signal in a learned contrast: a deterministic
    sufficient margin, with concentration supplied separately. -/
theorem contrast_margin (d A Q c z : ℝ)
    (hd : 0 ≤ d) (hQ : 0 < Q)
    (hA : Q-c*Real.sqrt Q ≤ A)
    (h : z ≤ d*(Real.sqrt Q-c)) :
    z ≤ d*A/Real.sqrt Q := by
  have hs : 0 < Real.sqrt Q := Real.sqrt_pos.2 hQ
  have he : Real.sqrt Q * Real.sqrt Q = Q := by
    nlinarith [Real.sq_sqrt hQ.le]
  have ha : (Real.sqrt Q-c)*Real.sqrt Q ≤ A := by
    nlinarith only [he, hA]
  have hm := mul_le_mul_of_nonneg_left ha hd
  apply (le_div_iff₀ hs).2
  calc
    z*Real.sqrt Q ≤ (d*(Real.sqrt Q-c))*Real.sqrt Q :=
      mul_le_mul_of_nonneg_right h hs.le
    _ = d*((Real.sqrt Q-c)*Real.sqrt Q) := by ring
    _ ≤ d*A := hm

/-- Exact scalar risk comparison for the learned contrast given
    the orthogonal projection identity proved in the analytic note. -/
theorem correction_improves_iff (energy captured : ℝ) :
    energy-captured+1 < energy ↔ 1 < captured := by
  constructor <;> intro h <;> linarith

/-- The gain in expected squared prediction loss of the correction
    relative to leaving the parent unchanged. -/
theorem correction_gain (energy captured : ℝ) :
    energy - (energy-captured+1) = captured-1 := by ring

/-- A concrete scaling window, parameterized by m = D^8,
    d = D^(-3), so the unguided scale vanishes and guided scale
    grows for fixed positive kappa. Only algebra, not a limit. -/
theorem collective_window (D k : ℝ) (hD : 0 < D) :
    D^8*(1/D^3)^4 = 1/D^4 ∧
    D^8*k*(1/D^3)^2 = k*D^2 := by
  constructor <;> field_simp [ne_of_gt hD] <;> ring

/-- The sign of a supported edit is not forced by earlier evidence.
    Both a reversed contrast and its null limit preserve the parent. -/
theorem reversible_edit (b d s : ℝ) :
    ((b-d*s)+(b+d*s))/2 = b ∧
    ((b+0*s)-(b-0*s))/2 = 0 := by
  constructor <;> ring

end SelfAbstraction.CollectiveCounterexamples
