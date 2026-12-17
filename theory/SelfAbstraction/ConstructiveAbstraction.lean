import Mathlib

open scoped BigOperators
noncomputable section

namespace SelfAbstraction.ConstructiveAbstraction

/-- Weighted mean attainment among a finite nonempty set with positive weights.
    The spectral argument supplies the weighted-mean identity. -/
theorem weighted_anchor_exists {I : Type*} [DecidableEq I]
    (A : Finset I) (hne : A.Nonempty) (w a : I → ℝ) (p : ℝ)
    (hw : ∀ i ∈ A, 0 < w i)
    (hmean : (∑ i ∈ A, w i * a i) = (∑ i ∈ A, w i)*p) :
    ∃ i ∈ A, p ≤ a i := by
  classical
  by_contra! hn
  have hlt : (∑ i ∈ A, w i*a i) < ∑ i ∈ A, w i*p := by
    apply Finset.sum_lt_sum
    · intro i hi
      exact mul_le_mul_of_nonneg_left (le_of_lt (hn i hi)) (hw i hi).le
    · obtain ⟨i, hi⟩ := hne
      exact ⟨i, hi, mul_lt_mul_of_pos_left (hn i hi) (hw i hi)⟩
  rw [hmean, ← Finset.sum_mul] at hlt
  exact (lt_irrefl _) hlt

/-- A sufficiently aligned anchor captures at least s²/E of the
    optimal bundle energy, given the PSD eigenvector certificate. -/
theorem anchor_energy (s E a captured : ℝ)
    (hs : 0 ≤ s) (hE : 0 < E)
    (ha : s/E ≤ a) (hc : s*a ≤ captured) :
    s^2/E ≤ captured := by
  calc
    s^2/E = s*(s/E) := by ring
    _ ≤ s*a := mul_le_mul_of_nonneg_left ha hs
    _ ≤ captured := hc

/-- Convert the captured energy into the additive oracle bound. -/
theorem anchor_oracle_bound (s E charge Fstar Fanchor : ℝ)
    (hE : 0 < E) (hstar : Fstar = s-charge)
    (ha : s^2/E-charge ≤ Fanchor) :
    Fstar-s*(1-s/E) ≤ Fanchor := by
  calc
    Fstar-s*(1-s/E) = s^2/E-charge := by rw [hstar]; ring
    _ ≤ Fanchor := ha

/-- Exactness for a rank-one optimal bundle. -/
theorem rank_one_exact (s E charge Fstar Fanchor : ℝ)
    (hE : 0 < E) (hp : s = E)
    (hstar : Fstar = s-charge) (ha : s^2/E-charge ≤ Fanchor)
    (hupper : Fanchor ≤ Fstar) : Fanchor = Fstar := by
  have h := anchor_oracle_bound s E charge Fstar Fanchor hE hstar ha
  rw [hp, div_self (ne_of_gt hE)] at h
  simp at h
  exact le_antisymm hupper h

/-- Positive-part thresholding preserves the uniform additive error. -/
theorem positive_part_stable (a b l e : ℝ)
    (h : |a-b| ≤ e) :
    |max (a-l) 0-max (b-l) 0| ≤ e := by
  have h₁ := (abs_le.mp h).1
  have h₂ := (abs_le.mp h).2
  have he : 0 ≤ e := le_trans (abs_nonneg _) h
  apply abs_le.mpr
  by_cases ha : 0 ≤ a-l
  · rw [max_eq_left ha]
    by_cases hb : 0 ≤ b-l
    · rw [max_eq_left hb]
      constructor <;> linarith
    · rw [max_eq_right (le_of_not_ge hb)]
      constructor <;> linarith
  · rw [max_eq_right (le_of_not_ge ha)]
    by_cases hb : 0 ≤ b-l
    · rw [max_eq_left hb]
      constructor <;> linarith
    · rw [max_eq_right (le_of_not_ge hb)]
      constructor <;> linarith

/-- Uniform approximation twice (selection and evaluation) plus proposal gap. -/
theorem noisy_oracle (truth optimum observed observedOpt D gap : ℝ)
    (h1 : optimum-D ≤ observedOpt)
    (h2 : observedOpt-gap ≤ observed)
    (h3 : observed-D ≤ truth) :
    optimum-2*D-gap ≤ truth := by linarith

/-- The scalar lower confidence bound on the squared effect. -/
theorem squared_effect_lower (z truth b : ℝ)
    (h : |z-truth| ≤ b) :
    (max (|z|-b) 0)^2 ≤ truth^2 := by
  have ht : |z| ≤ |truth|+b := by
    calc
      |z| = |(z-truth)+truth| := by congr 1 <;> ring
      _ ≤ |z-truth|+|truth| := abs_add_le _ _
      _ ≤ |truth|+b := by linarith
  have hmax : max (|z|-b) 0 ≤ |truth| :=
    max_le (by linarith) (abs_nonneg _)
  have hnon : 0 ≤ max (|z|-b) 0 := le_max_right _ _
  calc
    (max (|z|-b) 0)^2 ≤ |truth|^2 := by
      nlinarith [mul_nonneg (sub_nonneg.mpr hmax)
        (add_nonneg hnon (abs_nonneg truth))]
    _ = truth^2 := sq_abs truth

/-- Summed certified gains cannot overstate the actual bundle gain. -/
theorem certified_bundle {I : Type*} [DecidableEq I]
    (A : Finset I) (l gain : I → ℝ) (cost : ℝ)
    (h : ∀ i ∈ A, l i ≤ gain i)
    (haccept : cost < ∑ i ∈ A, l i) :
    0 < (∑ i ∈ A, gain i)-cost := by
  have hs : (∑ i ∈ A, l i) ≤ ∑ i ∈ A, gain i :=
    Finset.sum_le_sum h
  linarith

end SelfAbstraction.ConstructiveAbstraction
