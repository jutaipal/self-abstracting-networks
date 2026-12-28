import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Tactic
import AutoseedTheory.Classification

/-!
# Section 2: Identifiability, Sharp Detection Bounds & Impossibility Theorems

Proves the starting conjecture `|D| ≤ K * h² / 2 + 2 * ε` under the **weakest useful**
regularity condition (`K`-Lipschitz first derivative — `b''` need not even exist!), generalizes
it in one unified barrier-function proof to arbitrary **non-uniform grids** `(x - h1, x, x + h2)`
giving `|D_{h1, h2}| ≤ K * h1 * h2 / 2 + 2 * ε`, proves exact sharpness, derives necessary and
sufficient detection thresholds for BOTH positive and negative features, proves information-theoretic
impossibility below threshold and for smooth low-curvature signals, and proves formally that
rejecting the pure-background hypothesis does NOT identify the underlying mechanism.
-/

namespace AutoseedTheory

/-- Barycentric 3-point divided-difference curvature on an arbitrary non-uniform stencil
`(x - h1, x, x + h2)`. Reduces to `curv (f (x - h)) (f x) (f (x + h))` when `h1 = h2 = h`. -/
noncomputable def baryCurv (f : ℝ → ℝ) (x h1 h2 : ℝ) : ℝ :=
  f x - (h2 * f (x - h1) + h1 * f (x + h2)) / (h1 + h2)

/-- Uniform 3-point curvature operator `D(f, x, h)` equals `baryCurv f x h h`. -/
theorem baryCurv_uniform (f : ℝ → ℝ) (x h : ℝ) (hh : 0 < h) :
    baryCurv f x h h = curv (f (x - h)) (f x) (f (x + h)) := by
  unfold baryCurv curv
  have h2 : h + h ≠ 0 := by linarith
  field_simp [h2]
  ring

/-- Regularity predicate: `b` has derivative `b'` on `[a, c]` with `K`-Lipschitz slope
(strictly weaker than `C²` with `|b''| ≤ K`, yet yields the exact same sharp constant!). -/
def HasLipschitzDerivOn (b b' : ℝ → ℝ) (K a c : ℝ) : Prop :=
  (∀ t ∈ Set.Icc a c, HasDerivAt b (b' t) t) ∧
  (∀ u ∈ Set.Icc a c, ∀ v ∈ Set.Icc a c, |b' u - b' v| ≤ K * |u - v|)

/-- **Theorem 2.1 (Unified Sharp Background Bound for Uniform & Non-Uniform Stencils):**
If `b` has `K`-Lipschitz derivative on `[x - h1, x + h2]` (`h1, h2 > 0`, `K ≥ 0`), then
  `|baryCurv b x h1 h2| ≤ K * h1 * h2 / 2`.
Proof uses a barrier function `u±(t) = (K * h1 * h2 / 2) * t² ± φ(t)` and Mathlib's
`monotoneOn_of_deriv_nonneg` — zero integrals needed and exact sharp constant `1/2`! -/
theorem barycentric_background_bound
    {b b' : ℝ → ℝ} {K x h1 h2 : ℝ}
    (hh1 : 0 < h1) (hh2 : 0 < h2)
    (hreg : HasLipschitzDerivOn b b' K (x - h1) (x + h2)) :
    |baryCurv b x h1 h2| ≤ K * h1 * h2 / 2 := by
  have hsum : 0 < h1 + h2 := by linarith
  have hsum_ne : h1 + h2 ≠ 0 := ne_of_gt hsum
  -- Define φ(t) = (h2 * b(x - t*h1) + h1 * b(x + t*h2)) / (h1 + h2) - b(x) for t ∈ [0, 1]
  set φ : ℝ → ℝ := fun t => (h2 * b (x - t * h1) + h1 * b (x + t * h2)) / (h1 + h2) - b x
  have hφ0 : φ 0 = 0 := by
    simp only [φ, zero_mul, sub_zero, add_zero]
    field_simp [hsum_ne]; ring
  have hφ1 : φ 1 = -baryCurv b x h1 h2 := by
    simp only [φ, baryCurv, one_mul]; ring
  -- Derivative of φ at every t ∈ [0, 1]: φ'(t) = (h1 * h2 / (h1 + h2)) * (b'(x + t*h2) - b'(x - t*h1))
  have hφ_deriv : ∀ t ∈ Set.Icc (0 : ℝ) 1,
      HasDerivAt φ ((h1 * h2 / (h1 + h2)) * (b' (x + t * h2) - b' (x - t * h1))) t := by
    intro t ht
    have ht0 : 0 ≤ t := ht.1
    have ht1 : t ≤ 1 := ht.2
    have hmemL : x - t * h1 ∈ Set.Icc (x - h1) (x + h2) := ⟨by nlinarith, by nlinarith⟩
    have hmemR : x + t * h2 ∈ Set.Icc (x - h1) (x + h2) := ⟨by nlinarith, by nlinarith⟩
    have hdL : HasDerivAt (fun s => b (x - s * h1)) (b' (x - t * h1) * (-h1)) t := by
      have hlin : HasDerivAt (fun s => x - s * h1) (-h1) t := by
        simpa using (hasDerivAt_const t x).sub ((hasDerivAt_id t).mul_const h1)
      exact (hreg.1 _ hmemL).comp t hlin
    have hdR : HasDerivAt (fun s => b (x + s * h2)) (b' (x + t * h2) * h2) t := by
      have hlin : HasDerivAt (fun s => x + s * h2) h2 t := by
        simpa using (hasDerivAt_const t x).add ((hasDerivAt_id t).mul_const h2)
      exact (hreg.1 _ hmemR).comp t hlin
    have hdComb : HasDerivAt φ
        ((h2 * (b' (x - t * h1) * (-h1)) + h1 * (b' (x + t * h2) * h2)) / (h1 + h2) - 0) t :=
      (((hdL.const_mul h2).add (hdR.const_mul h1)).div_const (h1 + h2)).sub (hasDerivAt_const t (b x))
    convert hdComb using 1
    field_simp [hsum_ne]; ring
  -- Bound |φ'(t)| ≤ K * h1 * h2 * t on [0, 1]
  have hφ'_bound : ∀ t ∈ Set.Icc (0 : ℝ) 1,
      |(h1 * h2 / (h1 + h2)) * (b' (x + t * h2) - b' (x - t * h1))| ≤ K * h1 * h2 * t := by
    intro t ht
    have ht0 : 0 ≤ t := ht.1
    have ht1 : t ≤ 1 := ht.2
    have hmemL : x - t * h1 ∈ Set.Icc (x - h1) (x + h2) := ⟨by nlinarith, by nlinarith⟩
    have hmemR : x + t * h2 ∈ Set.Icc (x - h1) (x + h2) := ⟨by nlinarith, by nlinarith⟩
    have hlip := hreg.2 _ hmemR _ hmemL
    have hdiff : |(x + t * h2) - (x - t * h1)| = t * (h1 + h2) := by
      have hnn : 0 ≤ t * (h1 + h2) := mul_nonneg ht0 (le_of_lt hsum)
      have heq : (x + t * h2) - (x - t * h1) = t * (h1 + h2) := by ring
      rw [heq, abs_of_nonneg hnn]
    rw [hdiff] at hlip
    have hfac_pos : 0 < h1 * h2 / (h1 + h2) := div_pos (mul_pos hh1 hh2) hsum
    rw [abs_mul, abs_of_pos hfac_pos]
    calc (h1 * h2 / (h1 + h2)) * |b' (x + t * h2) - b' (x - t * h1)|
        ≤ (h1 * h2 / (h1 + h2)) * (K * (t * (h1 + h2))) :=
          mul_le_mul_of_nonneg_left hlip (le_of_lt hfac_pos)
      _ = K * h1 * h2 * t := by field_simp [hsum_ne]; ring
  -- Apply barrier function u_plus(t) = (K*h1*h2/2)*t² + φ(t) and u_minus(t) = (K*h1*h2/2)*t² - φ(t)
  have hbar : ∀ sgn : ℝ, |sgn| = 1 → 0 ≤ (K * h1 * h2 / 2) + sgn * φ 1 := by
    intro sgn hsgn
    set u : ℝ → ℝ := fun t => (K * h1 * h2 / 2) * t ^ 2 + sgn * φ t
    have hu_deriv : ∀ t ∈ Set.Icc (0 : ℝ) 1,
        HasDerivAt u (K * h1 * h2 * t + sgn * ((h1 * h2 / (h1 + h2)) * (b' (x + t * h2) - b' (x - t * h1)))) t := by
      intro t ht
      have hq : HasDerivAt (fun s : ℝ => (K * h1 * h2 / 2) * s ^ 2) (K * h1 * h2 * t) t := by
        have h1d : HasDerivAt (fun s : ℝ => s ^ 2) (2 * t) t := by
          simpa using hasDerivAt_pow 2 t
        convert h1d.const_mul (K * h1 * h2 / 2) using 1
        ring
      exact hq.add ((hφ_deriv t ht).const_mul sgn)
    have hcont : ContinuousOn u (Set.Icc 0 1) :=
      fun t ht => (hu_deriv t ht).continuousAt.continuousWithinAt
    have hdiff_on : DifferentiableOn ℝ u (interior (Set.Icc 0 1)) := by
      intro t ht
      have hmem : t ∈ Set.Icc (0 : ℝ) 1 := interior_subset ht
      exact (hu_deriv t hmem).differentiableAt.differentiableWithinAt
    have hnonneg : ∀ t ∈ interior (Set.Icc (0 : ℝ) 1), 0 ≤ deriv u t := by
      intro t ht
      have hmem : t ∈ Set.Icc (0 : ℝ) 1 := interior_subset ht
      rw [(hu_deriv t hmem).deriv]
      have hb := hφ'_bound t hmem
      have hab : |sgn * ((h1 * h2 / (h1 + h2)) * (b' (x + t * h2) - b' (x - t * h1)))| ≤ K * h1 * h2 * t := by
        rw [abs_mul, hsgn, one_mul]; exact hb
      linarith [neg_abs_le (sgn * ((h1 * h2 / (h1 + h2)) * (b' (x + t * h2) - b' (x - t * h1))))]
    have hmono : MonotoneOn u (Set.Icc 0 1) :=
      monotoneOn_of_deriv_nonneg (convex_Icc 0 1) hcont hdiff_on hnonneg
    have hle := hmono (show (0 : ℝ) ∈ Set.Icc 0 1 by norm_num) (show (1 : ℝ) ∈ Set.Icc 0 1 by norm_num) (by norm_num)
    simp only [u, hφ0, zero_pow (by norm_num : 2 ≠ 0), mul_zero, add_zero, one_pow, mul_one] at hle
    exact hle
  have h1 := hbar 1 (by norm_num)
  have h2 := hbar (-1) (by norm_num)
  rw [hφ1] at h1 h2
  rw [abs_le]
  constructor <;> linarith

/-- **Theorem 2.2 (Sharp Barycentric Noise Bound):**
For any pointwise noise `|η(t)| ≤ ε` and `h1, h2 > 0`, `|baryCurv η x h1 h2| ≤ 2 * ε`. -/
theorem barycentric_noise_bound {η : ℝ → ℝ} {x h1 h2 ε : ℝ}
    (hh1 : 0 < h1) (hh2 : 0 < h2)
    (hL : |η (x - h1)| ≤ ε) (h0 : |η x| ≤ ε) (hR : |η (x + h2)| ≤ ε) :
    |baryCurv η x h1 h2| ≤ 2 * ε := by
  unfold baryCurv
  have hsum : 0 < h1 + h2 := by linarith
  have havg : |(h2 * η (x - h1) + h1 * η (x + h2)) / (h1 + h2)| ≤ ε := by
    rw [abs_div, abs_of_pos hsum, div_le_iff₀ hsum]
    calc |h2 * η (x - h1) + h1 * η (x + h2)|
        ≤ |h2 * η (x - h1)| + |h1 * η (x + h2)| := abs_add_le _ _
      _ = h2 * |η (x - h1)| + h1 * |η (x + h2)| := by
          rw [abs_mul, abs_mul, abs_of_pos hh2, abs_of_pos hh1]
      _ ≤ h2 * ε + h1 * ε := by nlinarith
      _ = ε * (h1 + h2) := by ring
  calc |η x - (h2 * η (x - h1) + h1 * η (x + h2)) / (h1 + h2)|
      ≤ |η x| + |(h2 * η (x - h1) + h1 * η (x + h2)) / (h1 + h2)| := abs_sub _ _
    _ ≤ ε + ε := add_le_add h0 havg
    _ = 2 * ε := by ring

/-- **Theorem 2.3 (Proof of the Starting Conjecture: `|D| ≤ K*h²/2 + 2*ε`):**
Under any background `b` with `K`-Lipschitz derivative on `[x - h, x + h]` and any measurement
error `η` bounded pointwise by `ε`, the observed 3-point curvature satisfies
  `|D(b + η, x, h)| ≤ K * h² / 2 + 2 * ε`. -/
theorem background_noise_curv_bound
    {b b' η : ℝ → ℝ} {K x h ε : ℝ}
    (hh : 0 < h)
    (hreg : HasLipschitzDerivOn b b' K (x - h) (x + h))
    (hηL : |η (x - h)| ≤ ε) (hη0 : |η x| ≤ ε) (hηR : |η (x + h)| ≤ ε) :
    |curv ((b + η) (x - h)) ((b + η) x) ((b + η) (x + h))| ≤ K * h ^ 2 / 2 + 2 * ε := by
  have hsplit : curv ((b + η) (x - h)) ((b + η) x) ((b + η) (x + h)) =
      baryCurv b x h h + baryCurv η x h h := by
    rw [baryCurv_uniform b x h hh, baryCurv_uniform η x h hh]
    unfold curv; simp only [Pi.add_apply]; ring
  rw [hsplit]
  have hb := barycentric_background_bound hh hh hreg
  have hη := barycentric_noise_bound hh hh hηL hη0 hηR
  have hsq : K * h * h / 2 = K * h ^ 2 / 2 := by ring
  rw [hsq] at hb
  exact le_trans (abs_add_le _ _) (add_le_add hb hη)

/-- **Theorem 2.4 (Exact Sharpness of `|D| ≤ K*h²/2 + 2*ε`):**
For every `K ≥ 0`, `ε ≥ 0`, `x ∈ ℝ`, and `h > 0`, there exist an admissible `K`-Lipschitz-derivative
background `b` (`b(t) = -(K/2)*(t - x)²`) and admissible pointwise noise `η` (`|η| ≤ ε`)
attaining exact equality `D(b + η, x, h) = K*h²/2 + 2*ε`. -/
theorem background_noise_bound_sharp (K x h ε : ℝ) (hK : 0 ≤ K) (hh : 0 < h) (hε : 0 ≤ ε) :
    ∃ (b b' η : ℝ → ℝ),
      HasLipschitzDerivOn b b' K (x - h) (x + h) ∧
      (∀ t, |η t| ≤ ε) ∧
      curv ((b + η) (x - h)) ((b + η) x) ((b + η) (x + h)) = K * h ^ 2 / 2 + 2 * ε := by
  refine ⟨fun t => -(K / 2) * (t - x) ^ 2,
          fun t => -K * (t - x),
          fun t => if t = x then ε else -ε, ?_, ?_, ?_⟩
  · constructor
    · intro t _
      have h1 : HasDerivAt (fun s : ℝ => (s - x) ^ 2) (2 * (t - x)) t := by
        simpa using (hasDerivAt_pow 2 (t - x)).comp t ((hasDerivAt_id t).sub_const x)
      convert h1.const_mul (-(K / 2)) using 1; ring
    · intro u _ v _
      have heq : -K * (u - x) - -K * (v - x) = -K * (u - v) := by ring
      rw [heq, abs_mul, abs_neg, abs_of_nonneg hK]
  · intro t
    dsimp only
    split_ifs <;> simp [abs_of_nonneg hε]
  · unfold curv
    have hLne : x - h ≠ x := by linarith
    have hRne : x + h ≠ x := by linarith
    simp [Pi.add_apply, hLne, hRne]
    ring

/-- **Theorem 2.5 (Sufficient Condition for Guaranteed Positive & Negative Feature Detection):**
Let `y = b + s + η`.
  - If `D(s, x, h) > K*h² + 4*ε`, then `D(y, x, h) > K*h²/2 + 2*ε` (guaranteed positive rejection of `H₀`).
  - If `D(s, x, h) < -(K*h² + 4*ε)`, then `D(y, x, h) < -(K*h²/2 + 2*ε)` (guaranteed negative rejection of `H₀`). -/
theorem guaranteed_detection_sufficient
    {b b' s η : ℝ → ℝ} {K x h ε : ℝ}
    (hh : 0 < h)
    (hreg : HasLipschitzDerivOn b b' K (x - h) (x + h))
    (hηL : |η (x - h)| ≤ ε) (hη0 : |η x| ≤ ε) (hηR : |η (x + h)| ≤ ε) :
    (curv (s (x - h)) (s x) (s (x + h)) > K * h ^ 2 + 4 * ε →
      curv ((b + s + η) (x - h)) ((b + s + η) x) ((b + s + η) (x + h)) > K * h ^ 2 / 2 + 2 * ε) ∧
    (curv (s (x - h)) (s x) (s (x + h)) < -(K * h ^ 2 + 4 * ε) →
      curv ((b + s + η) (x - h)) ((b + s + η) x) ((b + s + η) (x + h)) < -(K * h ^ 2 / 2 + 2 * ε)) := by
  have hbn := background_noise_curv_bound hh hreg hηL hη0 hηR
  have hsplit : curv ((b + s + η) (x - h)) ((b + s + η) x) ((b + s + η) (x + h)) =
      curv ((b + η) (x - h)) ((b + η) x) ((b + η) (x + h)) +
      curv (s (x - h)) (s x) (s (x + h)) := by
    unfold curv; simp only [Pi.add_apply]; ring
  rw [abs_le] at hbn
  constructor
  · intro hs; rw [hsplit]; linarith
  · intro hs; rw [hsplit]; linarith

/-- **Theorem 2.6 (Information-Theoretic Impossibility Below Threshold `K*h² + 4*ε`):**
If a localized center feature `s` (`s(x) = A`, `s(x ± h) = 0`) has amplitude
`|A| ≤ K*h² + 4*ε`, then there exist admissible `(b₁, η₁)` and `(b₂, η₂)` such that
`b₁ + s + η₁` and `b₂ + 0 + η₂` produce the **EXACT SAME observations** at `x - h, x, x + h`.
Hence NO algorithm (deterministic or randomized) can guarantee distinguishing `s` from pure background! -/
theorem impossibility_below_threshold {K x h ε A : ℝ}
    (hK : 0 ≤ K) (hh : 0 < h) (hε : 0 ≤ ε) (hA : |A| ≤ K * h ^ 2 + 4 * ε) :
    ∃ (b1 b1' b2 b2' η1 η2 : ℝ → ℝ),
      HasLipschitzDerivOn b1 b1' K (x - h) (x + h) ∧
      HasLipschitzDerivOn b2 b2' K (x - h) (x + h) ∧
      (∀ t, |η1 t| ≤ ε) ∧ (∀ t, |η2 t| ≤ ε) ∧
      let s : ℝ → ℝ := fun t => if t = x then A else 0
      (b1 + s + η1) (x - h) = (b2 + η2) (x - h) ∧
      (b1 + s + η1) x       = (b2 + η2) x ∧
      (b1 + s + η1) (x + h) = (b2 + η2) (x + h) := by
  set M := K * h ^ 2 + 4 * ε
  have hMnn : 0 ≤ M := by
    change 0 ≤ K * h ^ 2 + 4 * ε
    nlinarith [sq_nonneg h]
  by_cases hM0 : M = 0
  · have hA0 : A = 0 := by rw [hM0] at hA; exact abs_nonpos_iff.mp hA
    refine ⟨0, 0, 0, 0, 0, 0, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · exact ⟨fun t _ => hasDerivAt_const t 0, fun u _ v _ => by simp; nlinarith [abs_nonneg (u - v)]⟩
    · exact ⟨fun t _ => hasDerivAt_const t 0, fun u _ v _ => by simp; nlinarith [abs_nonneg (u - v)]⟩
    · intro _; simp [hε]
    · intro _; simp [hε]
    · simp [hA0]
    · simp [hA0]
    · simp [hA0]
  · have hMpos : 0 < M := lt_of_le_of_ne hMnn (Ne.symm hM0)
    -- Scale the extremal witness by λ = A / M ∈ [-1, 1]
    set lam := A / M
    have hlam : |lam| ≤ 1 := by
      rw [abs_div, abs_of_pos hMpos, div_le_one hMpos]; exact hA
    refine ⟨fun t => (lam * K / 2) * (t - x) ^ 2,
            fun t => (lam * K) * (t - x),
            fun t => -(lam * K / 2) * (t - x) ^ 2 + lam * (K * h ^ 2 + 2 * ε),
            fun t => -(lam * K) * (t - x),
            fun t => if t = x then -(lam * ε) else lam * ε,
            fun t => if t = x then lam * ε else -(lam * ε),
            ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · constructor
      · intro t _
        have h1 : HasDerivAt (fun s : ℝ => (s - x) ^ 2) (2 * (t - x)) t := by
          simpa using (hasDerivAt_pow 2 (t - x)).comp t ((hasDerivAt_id t).sub_const x)
        convert h1.const_mul (lam * K / 2) using 1; ring
      · intro u _ v _
        have heq : (lam * K) * (u - x) - (lam * K) * (v - x) = lam * (K * (u - v)) := by ring
        rw [heq, abs_mul, abs_mul, abs_of_nonneg hK]
        calc |lam| * (K * |u - v|) ≤ 1 * (K * |u - v|) :=
              mul_le_mul_of_nonneg_right hlam (mul_nonneg hK (abs_nonneg _))
          _ = K * |u - v| := one_mul _
    · constructor
      · intro t _
        have h1 : HasDerivAt (fun s : ℝ => (s - x) ^ 2) (2 * (t - x)) t := by
          simpa using (hasDerivAt_pow 2 (t - x)).comp t ((hasDerivAt_id t).sub_const x)
        convert (h1.const_mul (-(lam * K / 2))).add (hasDerivAt_const t (lam * (K * h ^ 2 + 2 * ε))) using 1
        ring
      · intro u _ v _
        have heq : -(lam * K) * (u - x) - -(lam * K) * (v - x) = -(lam * (K * (u - v))) := by ring
        rw [heq, abs_neg, abs_mul, abs_mul, abs_of_nonneg hK]
        calc |lam| * (K * |u - v|) ≤ 1 * (K * |u - v|) :=
              mul_le_mul_of_nonneg_right hlam (mul_nonneg hK (abs_nonneg _))
          _ = K * |u - v| := one_mul _
    · intro t
      dsimp only
      split_ifs
      · rw [abs_neg, abs_mul, abs_of_nonneg hε]; nlinarith
      · rw [abs_mul, abs_of_nonneg hε]; nlinarith
    · intro t
      dsimp only
      split_ifs
      · rw [abs_mul, abs_of_nonneg hε]; nlinarith
      · rw [abs_neg, abs_mul, abs_of_nonneg hε]; nlinarith
    · have hne : x - h ≠ x := by linarith
      simp [Pi.add_apply, hne]; ring
    · have hAl : A = lam * (K * h ^ 2 + 4 * ε) := by
        simp only [lam, M]; field_simp [ne_of_gt hMpos]
      simp [Pi.add_apply, hAl]; ring
    · have hne : x + h ≠ x := by linarith
      simp [Pi.add_apply, hne]; ring

/-- **Theorem 2.7 (Smooth Curvature Indistinguishability at ALL Scales `h > 0`):**
If a smooth signal `s` itself belongs to the background regularity class (`K`-Lipschitz derivative
on `ℝ`), then `0 + s + 0` is identically equal to `s + 0 + 0` at **every** point `x` and **every**
scale `h > 0`. Therefore deterministic background–signal separation strictly requires a scale or
regularity gap (`K_signal > K_background`). -/
theorem smooth_feature_scale_impossibility {s s' : ℝ → ℝ} {K : ℝ}
    (hs : ∀ a c, HasLipschitzDerivOn s s' K a c) :
    ∃ (b b' : ℝ → ℝ), (∀ a c, HasLipschitzDerivOn b b' K a c) ∧ (∀ x, (0 + s) x = (b + 0) x) :=
  ⟨s, s', hs, fun x => by simp⟩

/-- **Theorem 2.8 (Rejection of Background ≠ Mechanistic Identification):**
Even when `D(y, x, h) = A` exceeds every detection threshold and rigorously refutes `H₀`,
three mutually incompatible physical mechanisms —
  (i)   a positive center spike `(0, A, 0)`,
  (ii)  symmetric negative neighbor craters `(-A, 0, -A)`, and
  (iii) an asymmetric single-sided negative dip `(0, 0, -2A)` —
all generate the **EXACT SAME curvature statistic `D = A`**!
Hence local curvature alone cannot distinguish center enrichment from neighbor depletion. -/
theorem rejection_not_mechanism_identification (A : ℝ) :
    curv 0 A 0 = A ∧
    curv (-A) 0 (-A) = A ∧
    curv 0 0 (-2 * A) = A := by
  unfold curv
  refine ⟨by ring, by ring, by ring⟩

end AutoseedTheory
