import Mathlib

open scoped BigOperators

noncomputable section

namespace SelfAbstraction.Identifiability

/-- Squared sufficient two-sided sub-Gaussian catalogue threshold.
    N is catalogue size, delta is the familywise error budget. -/
def thresholdSq (N delta : ℝ) : ℝ := 2 * Real.log (2 * N / delta)

/-- Reduction of a conditionally valid catalogue lowers the threshold.
    This is not a claim about data-dependent selection without calibration. -/
theorem thresholdSq_mono (K M delta : ℝ)
    (hK : 0 < K) (hKM : K ≤ M) (hd : 0 < delta) :
    thresholdSq K delta ≤ thresholdSq M delta := by
  unfold thresholdSq
  have hp : 0 < 2 * K / delta := by positivity
  have hle : 2 * K / delta ≤ 2 * M / delta :=
    div_le_div_of_nonneg_right (by linarith) (le_of_lt hd)
  exact mul_le_mul_of_nonneg_left (Real.log_le_log hp hle) (by norm_num)

theorem threshold_mono (K M delta : ℝ)
    (hK : 0 < K) (hKM : K ≤ M) (hd : 0 < delta) :
    Real.sqrt (thresholdSq K delta) ≤ Real.sqrt (thresholdSq M delta) :=
  Real.sqrt_le_sqrt (thresholdSq_mono K M delta hK hKM hd)

/-- The algebraic calibration of the two-sided exponential tail bound. -/
theorem tail_calibration (N delta : ℝ) (hN : 0 < N) (hd : 0 < delta) :
    2 * Real.exp (-thresholdSq N delta / 2) = delta / N := by
  have hp : 0 < 2 * N / delta := by positivity
  unfold thresholdSq
  rw [show -(2 * Real.log (2 * N / delta)) / 2 =
    -Real.log (2 * N / delta) by ring, Real.exp_neg, Real.exp_log hp]
  field_simp [ne_of_gt hN, ne_of_gt hd] <;> ring

/-- Finite union-budget arithmetic, conditional on the catalogue.
    The caller supplies valid null tail bounds and a probability union bound. -/
theorem catalogue_budget {I : Type*} [Fintype I] (p : I → ℝ) (delta : ℝ)
    (hn : 0 < (Fintype.card I : ℝ))
    (hp : ∀ i, p i ≤ delta / (Fintype.card I : ℝ)) :
    (∑ i, p i) ≤ delta := by
  calc
    (∑ i, p i) ≤ ∑ _i : I, delta / (Fintype.card I : ℝ) :=
      Finset.sum_le_sum (fun i _ => hp i)
    _ = (Fintype.card I : ℝ) * (delta / (Fintype.card I : ℝ)) := by
      simp [nsmul_eq_mul]
    _ = delta := by field_simp [ne_of_gt hn]

/-- Noise energy in k orthonormal coordinates of an isotropic error.
    sigma2 is the per-coordinate second moment; expectation linearity
    and the isotropic covariance condition are assumptions of the model. -/
theorem isotropic_energy (k : ℕ) (sigma2 : ℝ) :
    (∑ _i : Fin k, sigma2) = (k : ℝ) * sigma2 := by
  simp [nsmul_eq_mul]

theorem anchored_energy_le (k d : ℕ) (sigma2 : ℝ)
    (hkd : k ≤ d) (hs : 0 ≤ sigma2) :
    (∑ _i : Fin k, sigma2) ≤ ∑ _i : Fin d, sigma2 := by
  rw [isotropic_energy, isotropic_energy]
  exact mul_le_mul_of_nonneg_right (by exact_mod_cast hkd) hs

/-- Conditional projection risk: the omitted signal energy must be
    smaller than the removed noise energy for a strict improvement. -/
theorem projection_risk_iff (k d : ℕ) (sigma2 bias : ℝ) :
    bias + (k : ℝ) * sigma2 < (d : ℝ) * sigma2 ↔
      bias < ((d : ℝ) - (k : ℝ)) * sigma2 := by
  constructor <;> intro h <;> linarith

/-- Nominal power-law frontier for exponent one in standardized amplitude.
    General real-exponent formula and actual Gaussian power are analytical. -/
theorem frontier_ratio_sq (A TK TM : ℝ)
    (hA : 0 < A) (hK : 0 < TK) (hM : 0 < TM) :
    ((A / TK) / (A / TM)) ^ 2 = TM ^ 2 / TK ^ 2 := by
  field_simp [ne_of_gt hA, ne_of_gt hK, ne_of_gt hM] <;> ring

end SelfAbstraction.Identifiability
