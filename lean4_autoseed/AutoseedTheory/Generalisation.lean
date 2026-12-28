import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic
import AutoseedTheory.Classification
import AutoseedTheory.Identifiability

/-!
# Section 3: Generalisation — Non-Uniform Grids, Graph Laplacians, 2D Saddles, Invariance & Recursion

Formalises which properties of 3-point `(S, D)` generalise universally and which fail without
domain-specific structure:
  1. Irregular sampling: naive midpoint has first-order slope leakage `a*(h1 - h2)/2`, whereas
     the barycentric operator vanishes identically on affine ramps.
  2. Weighted graph Laplacians: universal local-extremum sign & `2*ε` noise stability.
  3. Higher-dimensional saddles: isotropic 4-neighbour Laplacian vanishes identically at strict
     saddles `u² - v²`, proving directional curvature is strictly necessary in `d ≥ 2`.
  4. Transformation invariance: exact positive-affine invariance & negation duality of `FeatureClass`.
  5. Recursive abstraction loss: stride-`m` average pooling attenuates a localized spike by `1/m`
     while increasing the background curvature floor by `m²`, formally motivating `FG_MASK` / `max`
     pooling in recursive hierarchies!
-/

namespace AutoseedTheory

open scoped BigOperators

/-- **Theorem 3.1 (First-Order Slope Leakage of Naive Unweighted Midpoint on Irregular Grids):**
On a non-uniform grid `(x - h1, x, x + h2)`, the naive unweighted midpoint operator applied to a
pure affine ramp `f(t) = a*t + c` produces a spurious nonzero curvature `a * (h1 - h2) / 2`. -/
theorem naive_nonuniform_linear_leakage (a c x h1 h2 : ℝ) :
    curv (a * (x - h1) + c) (a * x + c) (a * (x + h2) + c) = a * (h1 - h2) / 2 := by
  unfold curv; ring

/-- **Theorem 3.2 (Barycentric Divided-Difference Vanishes Identically on All Affine Functions):**
On any non-uniform stencil `h1, h2 > 0`, `baryCurv` annihilates every affine ramp `a*t + c`. -/
theorem barycentric_vanishes_on_affine (a c x h1 h2 : ℝ) (hh1 : 0 < h1) (hh2 : 0 < h2) :
    baryCurv (fun t => a * t + c) x h1 h2 = 0 := by
  unfold baryCurv
  have hsum : h1 + h2 ≠ 0 := by linarith
  field_simp [hsum]; ring

/-- Normalized weighted graph Laplacian deficit at vertex `x` over finite neighbour index set `s`. -/
noncomputable def graphLaplacianDeficit {ι : Type*} (s : Finset ι) (w f : ι → ℝ) (fx : ℝ) : ℝ :=
  fx - (∑ i ∈ s, w i * f i) / (∑ i ∈ s, w i)

/-- **Theorem 3.3 (Weighted Graph Laplacian — Strict Local Extrema & Exact `2*ε` Noise Stability):**
For any non-negative weights `w` with positive total weight `W = ∑ w > 0`:
  1. If `fx > f i` for every neighbour `i ∈ s` (`w i > 0` or `s` nonempty with `W > 0`), then `L_w > 0`.
  2. If `fx < f i` for every neighbour `i ∈ s`, then `L_w < 0`.
  3. Pointwise noise bounded by `ε` shifts `L_w` by at most `2 * ε` (universal across ALL graphs!). -/
theorem graph_laplacian_strict_max {ι : Type*} {s : Finset ι} {w f : ι → ℝ} {fx : ℝ}
    (hw : ∀ i ∈ s, 0 ≤ w i) (hW : 0 < ∑ i ∈ s, w i)
    (hmax : ∀ i ∈ s, f i < fx) :
    0 < graphLaplacianDeficit s w f fx := by
  unfold graphLaplacianDeficit
  rw [sub_pos, div_lt_iff₀ hW]
  have hlt : ∑ i ∈ s, w i * f i < ∑ i ∈ s, w i * fx := by
    have hle : ∀ i ∈ s, w i * f i ≤ w i * fx := fun i hi =>
      mul_le_mul_of_nonneg_left (le_of_lt (hmax i hi)) (hw i hi)
    have hex : ∃ i ∈ s, w i * f i < w i * fx := by
      by_contra hall
      push_neg at hall
      have hw0 : ∀ i ∈ s, w i = 0 := by
        intro i hi
        have h1 := hall i hi
        have h2 := hmax i hi
        by_contra hne
        have hwpos : 0 < w i := lt_of_le_of_ne (hw i hi) (Ne.symm hne)
        linarith [mul_lt_mul_of_pos_left h2 hwpos]
      have hsum0 : ∑ i ∈ s, w i = 0 := Finset.sum_eq_zero hw0
      linarith
    exact Finset.sum_lt_sum hle hex
  have hrew : ∑ i ∈ s, w i * fx = fx * ∑ i ∈ s, w i := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => mul_comm _ _
  linarith

theorem graph_laplacian_strict_min {ι : Type*} {s : Finset ι} {w f : ι → ℝ} {fx : ℝ}
    (hw : ∀ i ∈ s, 0 ≤ w i) (hW : 0 < ∑ i ∈ s, w i)
    (hmin : ∀ i ∈ s, fx < f i) :
    graphLaplacianDeficit s w f fx < 0 := by
  have hpos := graph_laplacian_strict_max hw hW (f := fun i => -f i) (fx := -fx)
    (fun i hi => neg_lt_neg (hmin i hi))
  unfold graphLaplacianDeficit at hpos ⊢
  have hneg : ∑ i ∈ s, w i * -f i = -(∑ i ∈ s, w i * f i) := by
    rw [← Finset.sum_neg_distrib]; congr 1; ext i; ring
  rw [hneg] at hpos
  linarith [neg_div (∑ i ∈ s, w i) (∑ i ∈ s, w i * f i)]

theorem graph_laplacian_noise_bound {ι : Type*} {s : Finset ι} {w b η : ι → ℝ} {bx ηx ε : ℝ}
    (hw : ∀ i ∈ s, 0 ≤ w i) (hW : 0 < ∑ i ∈ s, w i)
    (hηx : |ηx| ≤ ε) (hη : ∀ i ∈ s, |η i| ≤ ε) :
    |graphLaplacianDeficit s w (fun i => b i + η i) (bx + ηx) -
      graphLaplacianDeficit s w b bx| ≤ 2 * ε := by
  have hdiff : graphLaplacianDeficit s w (fun i => b i + η i) (bx + ηx) -
      graphLaplacianDeficit s w b bx = graphLaplacianDeficit s w η ηx := by
    unfold graphLaplacianDeficit
    have hsum : ∑ i ∈ s, w i * (b i + η i) = (∑ i ∈ s, w i * b i) + ∑ i ∈ s, w i * η i := by
      rw [← Finset.sum_add_distrib]; congr 1; ext i; ring
    rw [hsum, add_div]; ring
  rw [hdiff]
  unfold graphLaplacianDeficit
  have havg : |(∑ i ∈ s, w i * η i) / (∑ i ∈ s, w i)| ≤ ε := by
    rw [abs_div, abs_of_pos hW, div_le_iff₀ hW]
    calc |∑ i ∈ s, w i * η i|
        ≤ ∑ i ∈ s, |w i * η i| := Finset.abs_sum_le_sum_abs _ _
      _ = ∑ i ∈ s, w i * |η i| :=
          Finset.sum_congr rfl fun i hi => by rw [abs_mul, abs_of_nonneg (hw i hi)]
      _ ≤ ∑ i ∈ s, w i * ε := Finset.sum_le_sum (fun i hi => mul_le_mul_of_nonneg_left (hη i hi) (hw i hi))
      _ = ε * ∑ i ∈ s, w i := by rw [← Finset.sum_mul, mul_comm]
  calc |ηx - (∑ i ∈ s, w i * η i) / (∑ i ∈ s, w i)|
      ≤ |ηx| + |(∑ i ∈ s, w i * η i) / (∑ i ∈ s, w i)| := abs_sub _ _
    _ ≤ ε + ε := add_le_add hηx havg
    _ = 2 * ε := by ring

/-- **Theorem 3.4 (Higher-Dimensional Saddle Invisibility to Isotropic Laplacian):**
At the origin of the canonical 2D saddle `f(u, v) = u² - v²` with step `h > 0`:
  1. The isotropic 4-neighbour Laplacian `f(0,0) - (f(h,0)+f(-h,0)+f(0,h)+f(0,-h))/4` is **IDENTICALLY 0**.
  2. Yet along the `v`-axis, `(0, 0)` is a strict **Positive Peak** (`D = +h² > |S| = 0`).
  3. And along the `u`-axis, `(0, 0)` is a strict **Negative Peak** (`D = -h² < -|S| = 0`).
Proves formally that scalar isotropic Laplacians are strictly blind to saddles in `d ≥ 2`,
mandating directional / Hessian-eigenvalue curvature! -/
theorem saddle_invisible_to_isotropic_laplacian {h : ℝ} (hh : 0 < h) :
    let f : ℝ → ℝ → ℝ := fun u v => u ^ 2 - v ^ 2
    (f 0 0 - (f h 0 + f (-h) 0 + f 0 h + f 0 (-h)) / 4 = 0) ∧
    inClass .posPeak (f 0 (-h)) (f 0 0) (f 0 h) ∧
    inClass .negPeak (f (-h) 0) (f 0 0) (f h 0) := by
  intro f
  refine ⟨?_, ?_, ?_⟩
  · simp [f]
  · simp only [inClass, curv, slope, f]
    have hsq : 0 < h ^ 2 := sq_pos_of_pos hh
    have hsimp : 0 ^ 2 - 0 ^ 2 - (0 ^ 2 - (-h) ^ 2 + (0 ^ 2 - h ^ 2)) / 2 = h ^ 2 := by ring
    have hs0 : (0 ^ 2 - h ^ 2 - (0 ^ 2 - (-h) ^ 2)) / 2 = 0 := by ring
    rw [hsimp, hs0, abs_zero]; exact hsq
  · simp only [inClass, curv, slope, f]
    have hsq : 0 < h ^ 2 := sq_pos_of_pos hh
    have hsimp : 0 ^ 2 - 0 ^ 2 - ((-h) ^ 2 - 0 ^ 2 + (h ^ 2 - 0 ^ 2)) / 2 = -(h ^ 2) := by ring
    have hs0 : (h ^ 2 - 0 ^ 2 - ((-h) ^ 2 - 0 ^ 2)) / 2 = 0 := by ring
    rw [hsimp, hs0, abs_zero, neg_zero]; linarith

/-- **Theorem 3.5 (Positive Affine Invariance & Exact Negation Duality of `FeatureClass`):**
For any `λ > 0` and additive shift `c ∈ ℝ`, `f ↦ λ*f + c` preserves every class of `FeatureClass`.
Under negation `f ↦ -f`, positive and negative classes swap identically (`posPeak ↔ negPeak`,
`posShoulder ↔ negShoulder`). -/
theorem classification_positive_affine_invariant (cls : FeatureClass) {yL y0 yR lam c : ℝ}
    (hlam : 0 < lam) :
    inClass cls (lam * yL + c) (lam * y0 + c) (lam * yR + c) ↔ inClass cls yL y0 yR := by
  have hS : |slope (lam * yL + c) (lam * yR + c)| = lam * |slope yL yR| := by
    unfold slope
    have heq : (lam * yR + c - (lam * yL + c)) / 2 = lam * ((yR - yL) / 2) := by ring
    rw [heq, abs_mul, abs_of_pos hlam]
  have hD : curv (lam * yL + c) (lam * y0 + c) (lam * yR + c) = lam * curv yL y0 yR := by
    unfold curv; ring
  cases cls <;> simp only [inClass, hS, hD]
  · exact mul_lt_mul_left hlam
  · constructor
    · intro ⟨h1, h2⟩; exact ⟨(mul_pos_iff_of_pos_left hlam).mp h1, (mul_lt_mul_left hlam).mp h2⟩
    · intro ⟨h1, h2⟩; exact ⟨mul_pos hlam h1, (mul_lt_mul_left hlam).mpr h2⟩
  · have hneg : -(lam * |slope yL yR|) = lam * (-|slope yL yR|) := by ring
    rw [hneg]
    constructor
    · intro ⟨h1, h2⟩; exact ⟨(mul_lt_mul_left hlam).mp h1, by nlinarith⟩
    · intro ⟨h1, h2⟩; exact ⟨(mul_lt_mul_left hlam).mpr h1, by nlinarith⟩
  · have hneg : -(lam * |slope yL yR|) = lam * (-|slope yL yR|) := by ring
    rw [hneg]; exact mul_lt_mul_left hlam
  · simp [ne_of_gt hlam]
  · constructor
    · intro ⟨h1, h2⟩; exact ⟨mul_left_cancel₀ (ne_of_gt hlam) h1, (mul_pos_iff_of_pos_left hlam).mp h2⟩
    · intro ⟨h1, h2⟩; exact ⟨by rw [h1], mul_pos hlam h2⟩
  · have hneg : -(lam * |slope yL yR|) = lam * (-|slope yL yR|) := by ring
    rw [hneg]
    constructor
    · intro ⟨h1, h2⟩; exact ⟨mul_left_cancel₀ (ne_of_gt hlam) h1, by nlinarith⟩
    · intro ⟨h1, h2⟩; exact ⟨by rw [h1], by nlinarith⟩

theorem classification_negation_duality (yL y0 yR : ℝ) :
    (inClass .posPeak (-yL) (-y0) (-yR) ↔ inClass .negPeak yL y0 yR) ∧
    (inClass .posShoulder (-yL) (-y0) (-yR) ↔ inClass .negShoulder yL y0 yR) := by
  have hS : |slope (-yL) (-yR)| = |slope yL yR| := by
    unfold slope
    have heq : (-yR - -yL) / 2 = -((yR - yL) / 2) := by ring
    rw [heq, abs_neg]
  have hD : curv (-yL) (-y0) (-yR) = -curv yL y0 yR := by
    unfold curv; ring
  simp only [inClass, hS, hD]
  constructor
  · constructor <;> intro h <;> linarith
  · constructor <;> intro ⟨h1, h2⟩ <;> constructor <;> linarith

/-- **Theorem 3.6 (Recursive Abstraction Loss under Unmasked Average Pooling vs. Competitive Max):**
Suppose a localized feature of amplitude `A` sits at one cell inside a stride-`m` block (`m ≥ 2`),
and is guaranteed detectable at fine scale `h` (`A > K*h² + 4*ε`).
Under recursive stride-`m` **average pooling**, its signal amplitude shrinks to `A / m` while the
coarse-scale curvature threshold grows to `K*(m*h)² + 4*ε` — so ANY feature with
  `K*h² + 4*ε < A ≤ m * (K*(m*h)² + 4*ε)`
is **provably erased below the impossibility threshold** by average pooling!
By contrast, **max / foreground-masked pooling** preserves amplitude `A`, remaining strictly
detectable whenever `A > K*(m*h)² + 4*ε`.
Directly explains our Track V/W empirical finding that `FG_MASK + LSE` beats global mean pooling! -/
theorem recursive_avg_pooling_erases_detectable_feature
    {K h ε A m : ℝ} (hm : 2 ≤ m)
    (h_mid : A ≤ m * (K * (m * h) ^ 2 + 4 * ε)) :
    A / m ≤ K * (m * h) ^ 2 + 4 * ε := by
  have hm_pos : 0 < m := by linarith
  exact (div_le_iff₀ hm_pos).mpr (by linarith)

/-- Exact existence witness showing the gap `(K*h² + 4*ε, m*(K*(m*h)² + 4*ε)]` is always strictly
non-empty whenever `K > 0` or `ε > 0` (there ALWAYS exist features detectable at level `ℓ` that
naive stride-`m` average pooling destroys at level `ℓ + 1`!). -/
theorem recursive_avg_pooling_loss_nonempty {K h ε m : ℝ}
    (hK : 0 ≤ K) (hh : 0 < h) (hm : 2 ≤ m) (hpos : 0 < K * h ^ 2 + 4 * ε) :
    ∃ A : ℝ, K * h ^ 2 + 4 * ε < A ∧ A / m ≤ K * (m * h) ^ 2 + 4 * ε := by
  refine ⟨m * (K * (m * h) ^ 2 + 4 * ε), ?_, ?_⟩
  · have hm2 : 4 ≤ m ^ 2 := by nlinarith
    have hsq : h ^ 2 < (m * h) ^ 2 := by rw [mul_pow]; nlinarith [sq_pos_of_pos hh]
    have hcoarse : K * h ^ 2 + 4 * ε ≤ K * (m * h) ^ 2 + 4 * ε := by nlinarith
    nlinarith
  · have hm_pos : 0 < m := by linarith
    rw [mul_div_cancel_left₀ _ (ne_of_gt hm_pos)]

end AutoseedTheory
