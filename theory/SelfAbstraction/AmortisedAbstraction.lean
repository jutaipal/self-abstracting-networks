import Mathlib

open scoped BigOperators
noncomputable section

namespace SelfAbstraction.AmortisedAbstraction

/-- A shared rule pays its definition cost once; bounded-size activation
    cannot improve the objective if its total possible gain is too small. -/
theorem bounded_edit_barrier (cost gain q h : ℝ)
    (hg : gain ≤ q*h) (hc : q*h < cost) :
    0 < cost-gain := by linarith

/-- The best set of uses of an available rule includes exactly the
    positive net gains, up to ties. -/
theorem positive_part_upper {I : Type*} [DecidableEq I]
    (A : Finset I) (h : I → ℝ) :
    (∑ i ∈ A, h i) ≤ ∑ i ∈ A, max (h i) 0 := by
  apply Finset.sum_le_sum
  intro i hi
  exact le_max_left _ _

theorem positive_part_attained {I : Type*} [DecidableEq I]
    (A : Finset I) (h : I → ℝ) :
    (∑ i ∈ A.filter (fun i => 0 < h i), h i) =
      ∑ i ∈ A, max (h i) 0 := by
  classical
  rw [Finset.sum_filter]
  apply Finset.sum_congr rfl
  intro i hi
  split_ifs with hp
  · rw [max_eq_left (le_of_lt hp)]
  · rw [max_eq_right (le_of_not_gt hp)]

/-- A concrete strict separation between bounded and coordinated edits. -/
theorem eight_context_example (q : ℝ) (hq : q ≤ 5) :
    0 < 3-q/2 ∧ 3-(8:ℝ)/2 < 0 := by
  constructor <;> linarith

/-- The deterministic squared-loss interpolation identity underlying
    function-preserving expansion and contraction. -/
theorem bridge_identity (y f g t : ℝ) :
    (y-((1-t)*f+t*g))^2 =
      (1-t)*(y-f)^2+t*(y-g)^2-t*(1-t)*(g-f)^2 := by ring

/-- Risk does not exceed the initial risk along a squared-loss chord
    with a lower-risk endpoint, given the population chord identity. -/
theorem bridge_bound (r0 r1 dist t : ℝ)
    (hr : r1 ≤ r0) (hd : 0 ≤ dist) (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    (1-t)*r0+t*r1-t*(1-t)*dist ≤ r0 := by
  have h₁ := mul_le_mul_of_nonneg_left hr ht0
  have h₂ : 0 ≤ t*(1-t)*dist :=
    mul_nonneg (mul_nonneg ht0 (sub_nonneg.mpr ht1)) hd
  nlinarith only [h₁,h₂]

/-- Endpoint acceptance based on a simultaneous error certificate. -/
theorem certified_descent (old new empirical B eta : ℝ)
    (herror : |empirical-(old-new)| ≤ B)
    (haccept : B+eta < empirical) :
    new+eta < old := by
  have h := (abs_le.mp herror).2
  linarith

/-- Failure to accept a checked proposal certifies approximate
    optimality relative to that proposal, not to unchecked models. -/
theorem terminal_oracle (old new empirical B eta : ℝ)
    (herror : |empirical-(old-new)| ≤ B)
    (hstop : empirical ≤ B+eta) :
    old ≤ new+2*B+eta := by
  have h := (abs_le.mp herror).1
  linarith

/-- Exact noise cancellation for a paired squared-loss comparison. -/
theorem paired_loss (mu noise f g : ℝ) :
    ((mu+noise-f)^2-(mu+noise-g)^2) -
      ((mu-f)^2-(mu-g)^2) = 2*noise*(g-f) := by ring

end SelfAbstraction.AmortisedAbstraction
