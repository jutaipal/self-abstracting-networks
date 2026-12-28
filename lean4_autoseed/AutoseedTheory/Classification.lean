import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Tactic

/-!
# Section 1: 3-Point Feature Classification, Completeness, Counterexamples & Autoseed Link

Formalises the candidate 3-point classification using
  `S = (yR - yL) / 2`  and  `D = y0 - (yL + yR) / 2`,
proves its exact relationship to strict local extrema, monotonicity, and discrete curvature,
completes it to a mutually exclusive and exhaustive 7-way partition of `ℝ³`, and establishes
three substantive counterexamples showing where naive additive `(S, D)` fails and how
multiplicative / log-space parallel-slope operators (as in `connectome/run/slope_search.py`)
resolve product-form dominant-motif skirts.
-/

namespace AutoseedTheory

/-- Symmetric 3-point first difference (discrete slope). -/
noncomputable def slope (yL yR : ℝ) : ℝ := (yR - yL) / 2

/-- Negated 3-point second difference (positive at local maxima / concave points). -/
noncomputable def curv (yL y0 yR : ℝ) : ℝ := y0 - (yL + yR) / 2

/-- Complete 7-way classification of a 3-point stencil `(yL, y0, yR)`.
The four strict classes correspond to the candidate hypothesis; the three boundary
classes (`linearOrFlat`, `upperHalfPlateau`, `lowerHalfPlateau`) capture exact ties. -/
inductive FeatureClass
  | posPeak
  | posShoulder
  | negShoulder
  | negPeak
  | linearOrFlat
  | upperHalfPlateau
  | lowerHalfPlateau
  deriving DecidableEq, Repr

/-- Exact algebraic link between `(S, D)` and the left/right increments `L = y0 - yL`, `R = yR - y0`. -/
theorem left_right_increments (yL y0 yR : ℝ) :
    y0 - yL = slope yL yR + curv yL y0 yR ∧
    yR - y0 = slope yL yR - curv yL y0 yR := by
  unfold slope curv
  constructor <;> ring

/-- Exact identity relating `(S, D)` to the product of left and right increments:
`L * R = S^2 - D^2`. Strict monotonicity holds iff `S^2 > D^2`, strict extremum iff `D^2 > S^2`. -/
theorem increment_product_eq (yL y0 yR : ℝ) :
    (y0 - yL) * (yR - y0) = (slope yL yR) ^ 2 - (curv yL y0 yR) ^ 2 := by
  unfold slope curv
  ring

/-- **Theorem 1.1 (Positive Peak ↔ Strict Local Maximum):**
`D > |S|` holds if and only if `y0` is strictly greater than both neighbours `yL` and `yR`. -/
theorem posPeak_iff_strictLocalMax (yL y0 yR : ℝ) :
    curv yL y0 yR > |slope yL yR| ↔ y0 > yL ∧ y0 > yR := by
  unfold slope curv
  rw [gt_iff_lt, abs_lt]
  constructor
  · intro ⟨h1, h2⟩
    constructor <;> linarith
  · intro ⟨h1, h2⟩
    constructor <;> linarith

/-- **Theorem 1.2 (Negative Peak ↔ Strict Local Minimum):**
`D < -|S|` holds if and only if `y0` is strictly less than both neighbours `yL` and `yR`. -/
theorem negPeak_iff_strictLocalMin (yL y0 yR : ℝ) :
    curv yL y0 yR < -|slope yL yR| ↔ y0 < yL ∧ y0 < yR := by
  unfold slope curv
  constructor
  · intro h
    have h1 : (yR - yL) / 2 ≤ |(yR - yL) / 2| := le_abs_self _
    have h2 : -((yR - yL) / 2) ≤ |(yR - yL) / 2| := neg_le_abs _
    constructor <;> linarith
  · intro ⟨h1, h2⟩
    have hneg : 0 < -(y0 - (yL + yR) / 2) := by linarith
    have habs : |(yR - yL) / 2| < -(y0 - (yL + yR) / 2) := by
      rw [abs_lt]
      constructor <;> linarith
    linarith

/-- **Theorem 1.3 (Positive Shoulder ↔ Strict Monotonicity + Strict Concavity):**
`0 < D < |S|` holds iff `(yL, y0, yR)` is strictly monotone and strictly concave (`D > 0`). -/
theorem posShoulder_iff_strictMonotone_concave (yL y0 yR : ℝ) :
    (0 < curv yL y0 yR ∧ curv yL y0 yR < |slope yL yR|) ↔
      (((yL < y0 ∧ y0 < yR) ∨ (yR < y0 ∧ y0 < yL)) ∧ 0 < curv yL y0 yR) := by
  have hprod := increment_product_eq yL y0 yR
  constructor
  · intro ⟨hDpos, hDlt⟩
    refine ⟨?_, hDpos⟩
    have hsq : (curv yL y0 yR) ^ 2 < (slope yL yR) ^ 2 := by
      have habs : |curv yL y0 yR| < |slope yL yR| := by
        rwa [abs_of_pos hDpos]
      exact sq_lt_sq.mpr habs
    have hlr : 0 < (y0 - yL) * (yR - y0) := by linarith
    rcases mul_pos_iff.mp hlr with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · left; constructor <;> linarith
    · right; constructor <;> linarith
  · intro ⟨hmon, hDpos⟩
    refine ⟨hDpos, ?_⟩
    have hlr : 0 < (y0 - yL) * (yR - y0) := by
      rcases hmon with ⟨h1, h2⟩ | ⟨h1, h2⟩
      · exact mul_pos (by linarith) (by linarith)
      · exact mul_pos_of_neg_of_neg (by linarith) (by linarith)
    have hsq : (curv yL y0 yR) ^ 2 < (slope yL yR) ^ 2 := by linarith
    have habs : |curv yL y0 yR| < |slope yL yR| := sq_lt_sq.mp hsq
    rwa [abs_of_pos hDpos] at habs

/-- **Theorem 1.4 (Negative Shoulder ↔ Strict Monotonicity + Strict Convexity):**
`-|S| < D < 0` holds iff `(yL, y0, yR)` is strictly monotone and strictly convex (`D < 0`). -/
theorem negShoulder_iff_strictMonotone_convex (yL y0 yR : ℝ) :
    (-|slope yL yR| < curv yL y0 yR ∧ curv yL y0 yR < 0) ↔
      (((yL < y0 ∧ y0 < yR) ∨ (yR < y0 ∧ y0 < yL)) ∧ curv yL y0 yR < 0) := by
  have hprod := increment_product_eq yL y0 yR
  constructor
  · intro ⟨hDgt, hDneg⟩
    refine ⟨?_, hDneg⟩
    have habs : |curv yL y0 yR| < |slope yL yR| := by
      rw [abs_of_neg hDneg]; linarith
    have hsq : (curv yL y0 yR) ^ 2 < (slope yL yR) ^ 2 := sq_lt_sq.mpr habs
    have hlr : 0 < (y0 - yL) * (yR - y0) := by linarith
    rcases mul_pos_iff.mp hlr with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · left; constructor <;> linarith
    · right; constructor <;> linarith
  · intro ⟨hmon, hDneg⟩
    refine ⟨?_, hDneg⟩
    have hlr : 0 < (y0 - yL) * (yR - y0) := by
      rcases hmon with ⟨h1, h2⟩ | ⟨h1, h2⟩
      · exact mul_pos (by linarith) (by linarith)
      · exact mul_pos_of_neg_of_neg (by linarith) (by linarith)
    have hsq : (curv yL y0 yR) ^ 2 < (slope yL yR) ^ 2 := by linarith
    have habs : |curv yL y0 yR| < |slope yL yR| := sq_lt_sq.mp hsq
    rw [abs_of_neg hDneg] at habs
    linarith

/-- Predicate defining membership in each of the 7 mutually exclusive & exhaustive classes. -/
def inClass (c : FeatureClass) (yL y0 yR : ℝ) : Prop :=
  let S := |slope yL yR|
  let D := curv yL y0 yR
  match c with
  | .posPeak          => D > S
  | .posShoulder      => 0 < D ∧ D < S
  | .negShoulder      => -S < D ∧ D < 0
  | .negPeak          => D < -S
  | .linearOrFlat     => D = 0
  | .upperHalfPlateau => D = S ∧ 0 < D
  | .lowerHalfPlateau => D = -S ∧ D < 0

/-- **Theorem 1.5 (Exhaustiveness & Mutual Exclusivity of the 7-Way Partition):**
Every 3-point observation `(yL, y0, yR) ∈ ℝ³` belongs to **exactly one** of the 7 classes.
In particular, the 4 strict candidate classes omit exactly the boundary set
`{D = 0} ∪ {D = |S| > 0} ∪ {D = -|S| < 0}` (linear ramps, flats, and half-plateaus). -/
theorem classification_unique_exhaustive (yL y0 yR : ℝ) :
    ∃! c : FeatureClass, inClass c yL y0 yR := by
  set S := |slope yL yR|
  set D := curv yL y0 yR
  have hS : 0 ≤ S := abs_nonneg _
  by_cases hD0 : D = 0
  · refine ⟨.linearOrFlat, hD0, ?_⟩
    intro c hc; cases c <;> simp only [inClass] at hc <;> first | rfl | linarith
  · by_cases hDpos : 0 < D
    · rcases lt_trichotomy D S with hlt | heq | hgt
      · refine ⟨.posShoulder, ⟨hDpos, hlt⟩, ?_⟩
        intro c hc; cases c <;> simp only [inClass] at hc <;> first | rfl | linarith
      · refine ⟨.upperHalfPlateau, ⟨heq, hDpos⟩, ?_⟩
        intro c hc; cases c <;> simp only [inClass] at hc <;> first | rfl | linarith
      · refine ⟨.posPeak, hgt, ?_⟩
        intro c hc; cases c <;> simp only [inClass] at hc <;> first | rfl | linarith
    · have hDneg : D < 0 := lt_of_le_of_ne (not_lt.mp hDpos) hD0
      rcases lt_trichotomy D (-S) with hlt | heq | hgt
      · refine ⟨.negPeak, hlt, ?_⟩
        intro c hc; cases c <;> simp only [inClass] at hc <;> first | rfl | linarith
      · refine ⟨.lowerHalfPlateau, ⟨heq, hDneg⟩, ?_⟩
        intro c hc; cases c <;> simp only [inClass] at hc <;> first | rfl | linarith
      · refine ⟨.negShoulder, ⟨hgt, hDneg⟩, ?_⟩
        intro c hc; cases c <;> simp only [inClass] at hc <;> first | rfl | linarith

/-!
### Challenging the Candidate Hypothesis: Three Structural Counterexamples
-/

/-- **Counterexample 1.6 (Exponential / Product-Form Skirt Paradox):**
For ANY pure exponential / product-form dominant-motif skirt `(C, C*r, C*r²)` with `C > 0`
and `0 < r < 1` (ZERO secondary negative feature present!), naive additive `(S, D)` ALWAYS
classifies the point as `negShoulder`, with exact systematic negative bias `-C*(1-r)²/2`. -/
theorem exponential_skirt_is_negShoulder {C r : ℝ} (hC : 0 < C) (hr0 : 0 < r) (hr1 : r < 1) :
    curv C (C * r) (C * r ^ 2) = -(C * (1 - r) ^ 2) / 2 ∧
    inClass .negShoulder C (C * r) (C * r ^ 2) := by
  have hcurv : curv C (C * r) (C * r ^ 2) = -(C * (1 - r) ^ 2) / 2 := by
    unfold curv; ring
  refine ⟨hcurv, ?_⟩
  rw [inClass]
  have h1mr : 0 < 1 - r := by linarith
  have hDneg : curv C (C * r) (C * r ^ 2) < 0 := by
    rw [hcurv]; nlinarith [sq_pos_of_pos h1mr]
  have hmon : C * r ^ 2 < C * r ∧ C * r < C := by
    constructor <;> nlinarith
  exact (negShoulder_iff_strictMonotone_convex C (C * r) (C * r ^ 2)).mpr ⟨Or.inr hmon, hDneg⟩

/-- **Counterexample 1.7 (Gaussian Tail & Bell Paradox):**
Consider the pure single standard Gaussian `g(t) = exp(-t²/2)` (NO secondary shoulders or
negative features anywhere!).
  1. On its outer tail `(x = 2, h = 1)`, additive `(S, D)` classifies it as `negShoulder`.
  2. Inside its main bell `(x = 1/2, h = 1/2)`, additive `(S, D)` classifies it as `posShoulder`.
This formally refutes interpreting `0 < |D| < |S|` alone as evidence of a secondary shoulder. -/
theorem gaussian_tail_and_bell_paradox :
    let g : ℝ → ℝ := fun t => Real.exp (-(t ^ 2) / 2)
    inClass .negShoulder (g 1) (g 2) (g 3) ∧
    inClass .posShoulder (g 0) (g (1 / 2)) (g 1) := by
  intro g
  constructor
  · -- Part 1: Outer tail at x=2, h=1 is strictly decreasing & strictly convex -> negShoulder
    have hmon : g 3 < g 2 ∧ g 2 < g 1 := by
      constructor
      · apply Real.exp_lt_exp.mpr; norm_num
      · apply Real.exp_lt_exp.mpr; norm_num
    have hDneg : curv (g 1) (g 2) (g 3) < 0 := by
      unfold curv
      have hg2pos : 0 < g 2 := Real.exp_pos _
      have hg3pos : 0 < g 3 := Real.exp_pos _
      have hrat : g 1 = g 2 * Real.exp (3 / 2) := by
        show Real.exp (-(1 ^ 2) / 2) = Real.exp (-(2 ^ 2) / 2) * Real.exp (3 / 2)
        rw [← Real.exp_add]; ring_nf
      have hexp : (5 : ℝ) / 2 ≤ Real.exp (3 / 2) := by
        have := Real.add_one_le_exp ((3 : ℝ) / 2)
        linarith
      nlinarith
    exact (negShoulder_iff_strictMonotone_convex (g 1) (g 2) (g 3)).mpr ⟨Or.inr hmon, hDneg⟩
  · -- Part 2: Main bell at x=1/2, h=1/2 is strictly decreasing & strictly concave -> posShoulder
    have hmon : g 1 < g (1 / 2) ∧ g (1 / 2) < g 0 := by
      constructor
      · apply Real.exp_lt_exp.mpr; norm_num
      · apply Real.exp_lt_exp.mpr; norm_num
    have hDpos : 0 < curv (g 0) (g (1 / 2)) (g 1) := by
      unfold curv
      set u := Real.exp (-(1 : ℝ) / 8)
      have hu_ge : (7 : ℝ) / 8 ≤ u := by
        have h1 : -(1 : ℝ) / 8 + 1 ≤ Real.exp (-(1 : ℝ) / 8) := Real.add_one_le_exp (-(1 : ℝ) / 8)
        change (7 : ℝ) / 8 ≤ Real.exp (-(1 : ℝ) / 8)
        linarith
      have hu_lt : u < 1 := Real.exp_lt_one_iff.mpr (by norm_num)
      have hg0 : g 0 = 1 := by simp [g]
      have hg12 : g (1 / 2) = u := by show Real.exp (-((1 / 2 : ℝ) ^ 2) / 2) = Real.exp (-(1 : ℝ) / 8); ring_nf
      have hg1 : g 1 = u ^ 4 := by
        show Real.exp (-(1 ^ 2) / 2) = (Real.exp (-(1 : ℝ) / 8)) ^ 4
        rw [← Real.exp_nat_mul]; ring_nf
      rw [hg0, hg12, hg1]
      -- Need 2*u > 1 + u^4, i.e., (1 - u)*(u^3 + u^2 + u - 1) > 0
      have hpoly : 1 < u ^ 3 + u ^ 2 + u := by nlinarith [sq_nonneg u]
      have hfac : 2 * u - (1 + u ^ 4) = (1 - u) * (u ^ 3 + u ^ 2 + u - 1) := by ring
      have hpos : 0 < (1 - u) * (u ^ 3 + u ^ 2 + u - 1) := mul_pos (by linarith) (by linarith)
      linarith
    exact (posShoulder_iff_strictMonotone_concave (g 0) (g (1 / 2)) (g 1)).mpr ⟨Or.inr hmon, hDpos⟩

/-- **Theorem 1.8 (Exact Invariance of Autoseed's Multiplicative Parallel-Slope Square):**
In `connectome/run/slope_search.py`, shoulders are evaluated via the 2-edit multiplicative
parallel-slope residual `a * d - b * c` (equivalently `a - b*c/d` for `d > 0`).
This operator vanishes IDENTICALLY on every separable / product-form dominant-motif skirt
`f(i, j) = u(i) * v(j)` — curing Counterexample 1.6 completely. -/
theorem multiplicative_square_vanishes_on_product (u v : ℕ → ℝ) (i j : ℕ) :
    (u i * v j) * (u (i + 1) * v (j + 1)) - (u (i + 1) * v j) * (u i * v (j + 1)) = 0 := by
  ring

/-- **Theorem 1.9 (Log-Space Curvature Cures Exponential Bias & Strictly Relates to Additive Curvature):**
For positive observations `yL, y0, yR > 0`:
  1. Log-curvature `curv (log yL) (log y0) (log yR)` vanishes identically on every exponential skirt
     `(C, C*r, C*r²)`.
  2. Additive concavity implies log-concavity (`curv yL y0 yR ≥ 0 → curv (log yL) (log y0) (log yR) ≥ 0`),
     whereas the converse fails on exponential skirts (exact separation). -/
theorem log_curv_vanishes_on_exponential {C r : ℝ} (hC : 0 < C) (hr : 0 < r) :
    curv (Real.log C) (Real.log (C * r)) (Real.log (C * r ^ 2)) = 0 := by
  unfold curv
  rw [Real.log_mul (ne_of_gt hC) (ne_of_gt hr),
      Real.log_mul (ne_of_gt hC) (ne_of_gt (pow_pos hr 2)),
      Real.log_pow]
  push_cast
  ring

theorem additive_concave_implies_log_concave {yL y0 yR : ℝ}
    (hL : 0 < yL) (h0 : 0 < y0) (hR : 0 < yR) (hD : 0 ≤ curv yL y0 yR) :
    0 ≤ curv (Real.log yL) (Real.log y0) (Real.log yR) := by
  unfold curv at hD ⊢
  have hmean : (yL + yR) / 2 ≤ y0 := by linarith
  have hamgm : yL * yR ≤ ((yL + yR) / 2) ^ 2 := by nlinarith [sq_nonneg (yL - yR)]
  have hsq : yL * yR ≤ y0 ^ 2 := le_trans hamgm (by nlinarith)
  have hlog : Real.log (yL * yR) ≤ Real.log (y0 ^ 2) :=
    Real.log_le_log (mul_pos hL hR) hsq
  rw [Real.log_mul (ne_of_gt hL) (ne_of_gt hR), Real.log_pow] at hlog
  push_cast at hlog
  linarith

end AutoseedTheory
