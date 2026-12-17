import Mathlib

noncomputable section

namespace SelfAbstraction.EfficiencyTransfer

/-- Executed dense versus shared matrix-vector MAC counts. -/
theorem shared_count_iff (d j r : ℝ) (h : 0 < d+j) :
    r*(d+j) < d*j ↔ r < d*j/(d+j) := by
  exact (lt_div_iff₀ h).symm

/-- One output, no reuse: a materialized dense column is no more expensive. -/
theorem single_output (d r : ℝ) (hd : 0 ≤ d) (hr : 1 ≤ r) :
    d ≤ d*r+r := by
  have h := mul_le_mul_of_nonneg_left hr hd
  nlinarith

/-- Bias-variance comparison for independent Gaussian OLS transfer,
    given the analytical inverse-Wishart risk formulas. -/
theorem transfer_iff (n d r q v : ℝ)
    (hd : 0 < n-d-1) (hr : 0 < n-r-1)
    (hn : 0 < n-1) :
    q+(v+q)*r/(n-r-1) < v*d/(n-d-1) ↔
      q < v*(d-r)/(n-d-1) := by
  have hprod : 0 < (n-r-1)*(n-d-1) := mul_pos hr hd
  have he :
      (v*d/(n-d-1)-(q+(v+q)*r/(n-r-1))) *
        ((n-r-1)*(n-d-1)) =
      (v*(d-r)-q*(n-d-1))*(n-1) := by
    field_simp [ne_of_gt hd, ne_of_gt hr]
    <;> ring
  constructor
  · intro h
    have hp : 0 < (v*d/(n-d-1)-(q+(v+q)*r/(n-r-1))) *
        ((n-r-1)*(n-d-1)) :=
      mul_pos (sub_pos.mpr h) hprod
    rw [he] at hp
    apply (lt_div_iff₀ hd).2
    exact sub_pos.mp (pos_of_mul_pos_left hp hn.le)
  · intro h
    have hp : 0 < (v*(d-r)-q*(n-d-1))*(n-1) :=
      mul_pos (sub_pos.mpr ((lt_div_iff₀ hd).1 h)) hn
    rw [← he] at hp
    exact sub_pos.mp (pos_of_mul_pos_left hp hprod.le)

/-- Exact target sample requirement above the irreducible projection bias. -/
theorem samples_iff (n r q v e : ℝ)
    (hn : 0 < n-r-1) (he : 0 < e-q) :
    q+(v+q)*r/(n-r-1) ≤ e ↔
      r+1+r*(v+q)/(e-q) ≤ n := by
  constructor
  · intro h
    have h₁ : (v+q)*r/(n-r-1) ≤ e-q := by linarith
    have h₂ := (div_le_iff₀ hn).1 h₁
    have h₃ : r*(v+q)/(e-q) ≤ n-r-1 := by
      apply (div_le_iff₀ he).2
      nlinarith only [h₂]
    linarith
  · intro h
    have h₁ : r*(v+q)/(e-q) ≤ n-r-1 := by linarith
    have h₂ := (div_le_iff₀ he).1 h₁
    have h₃ : (v+q)*r/(n-r-1) ≤ e-q := by
      apply (div_le_iff₀ hn).2
      nlinarith only [h₂]
    linarith

/-- Increasing data cannot remove a fixed positive projection bias. -/
theorem bias_floor (n r q v : ℝ)
    (hn : 0 < n-r-1) (hv : 0 ≤ v+q) (hr : 0 ≤ r) :
    q ≤ q+(v+q)*r/(n-r-1) := by
  have h : 0 ≤ (v+q)*r/(n-r-1) :=
    div_nonneg (mul_nonneg hv hr) hn.le
  linarith

end SelfAbstraction.EfficiencyTransfer
