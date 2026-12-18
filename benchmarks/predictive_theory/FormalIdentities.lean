import Mathlib

/-!
Algebraic core of the numerical prediction theory. These theorem statements
are Lean drafts: Mathlib/Lean is not installed in this execution environment,
so the source has NOT been compiled here. SymPy independently verifies the
corresponding rational identities (verify_identities.py).
-/

namespace PredictiveTheory

theorem shrinkage_identity (A V w : ℝ) (h : A + V ≠ 0) :
    V * w^2 + A * (1-w)^2 =
      (A+V) * (w-A/(A+V))^2 + A*V/(A+V) := by
  field_simp [h] <;> ring

theorem optimal_shrinkage_lower_bound (A V w : ℝ) (h : 0 < A+V) :
    A*V/(A+V) ≤ V*w^2+A*(1-w)^2 := by
  rw [shrinkage_identity A V w (ne_of_gt h)]
  have hs : 0 ≤ (A+V) * (w-A/(A+V))^2 :=
    mul_nonneg (le_of_lt h) (sq_nonneg _)
  linarith

theorem replicate_risk_identity (a b f : ℝ) :
    (a-f)*(b-f) = ((a+b)/2-f)^2-(a-b)^2/4 := by
  ring

theorem replicate_difference_identity (a b f g : ℝ) :
    (a-f)*(b-f)-(a-g)*(b-g) =
      ((a+b)/2-f)^2-((a+b)/2-g)^2 := by
  ring

theorem ap_swap_identity (p q c : ℝ) :
    c*(p*(1-q)-q*(1-p)) = c*(p-q) := by
  ring

theorem ap_swap_nonnegative (p q c : ℝ) (hpq : q ≤ p) (hc : 0 ≤ c) :
    0 ≤ c*(p*(1-q)-q*(1-p)) := by
  rw [ap_swap_identity]
  exact mul_nonneg hc (sub_nonneg.mpr hpq)

theorem block_variance_identity (B M V C : ℝ)
    (hB : B ≠ 0) (hM : M ≠ 0) :
    (B*M*V+B*M*(M-1)*C)/(B*M)^2 =
      (V+(M-1)*C)/(B*M) := by
  field_simp [hB,hM] <;> ring

end PredictiveTheory
