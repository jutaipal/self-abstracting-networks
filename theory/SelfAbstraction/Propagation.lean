import Mathlib

open scoped BigOperators

noncomputable section

namespace SelfAbstraction.Propagation

/-- Deterministic large-dimensional limit of the independent Gaussian query.
    This definition does not assert that repeated empirical queries obey it. -/
def step (c a : ℝ) : ℝ := c * a / (1 + c * a)

theorem step_nonneg (c a : ℝ) (hc : 0 ≤ c) (ha : 0 ≤ a) :
    0 ≤ step c a := by
  unfold step
  positivity

theorem step_mono (c a b : ℝ) (hc : 0 ≤ c)
    (ha : 0 ≤ a) (hab : a ≤ b) : step c a ≤ step c b := by
  have hb : 0 ≤ b := ha.trans hab
  have hp : 0 < 1 + c * a := by positivity
  have hq : 0 < 1 + c * b := by positivity
  unfold step
  apply (div_le_div_iff₀ hp hq).2
  nlinarith [mul_le_mul_of_nonneg_left hab hc]

/-- The fixed alignment margin is invariant under the scalar update. -/
theorem step_ge_of_margin (c a : ℝ) (hc : 0 ≤ c) (ha : 0 ≤ a)
    (hm : 1 ≤ c * (1 - a)) : a ≤ step c a := by
  have hp : 0 < 1 + c * a := by positivity
  unfold step
  apply (le_div_iff₀ hp).2
  nlinarith [mul_nonneg ha (sub_nonneg.mpr hm)]

theorem step_le_linear (c a : ℝ) (hc : 0 ≤ c) (ha : 0 ≤ a) :
    step c a ≤ c * a := by
  have hp : 0 < 1 + c * a := by positivity
  unfold step
  apply (div_le_iff₀ hp).2
  nlinarith [sq_nonneg (c * a)]

theorem reciprocal_step (c a : ℝ) (hc : 0 < c) (ha : 0 < a) :
    1 / step c a = 1 + (1 / c) * (1 / a) := by
  have hp : 0 < 1 + c * a := by positivity
  unfold step
  field_simp [ne_of_gt hc, ne_of_gt ha, ne_of_gt hp] <;> ring

theorem positive_fixed_point (c : ℝ) (hc : 1 < c) :
    step c (1 - 1/c) = 1 - 1/c := by
  have hn : c ≠ 0 := by linarith
  have hd : 1 + c * (1 - 1/c) = c := by
    field_simp [hn] <;> ring
  unfold step
  rw [hd]
  field_simp [hn] <;> ring

/-- Layer-specific gains, so a single weak layer need not be conflated
    with a constant-gain recurrence. -/
def trajectory (c : ℕ → ℝ) (a₀ : ℝ) : ℕ → ℝ
  | 0 => a₀
  | n + 1 => step (c n) (trajectory c a₀ n)

theorem scalar_chain_invariant (c : ℕ → ℝ) (a₀ η : ℝ)
    (hη : 0 ≤ η) (hinit : η ≤ a₀)
    (hc : ∀ n, 0 ≤ c n) (hm : ∀ n, 1 ≤ c n * (1-η)) :
    ∀ n, η ≤ trajectory c a₀ n := by
  intro n
  induction n with
  | zero => exact hinit
  | succ n ih =>
    change η ≤ step (c n) (trajectory c a₀ n)
    exact le_trans (step_ge_of_margin (c n) η (hc n) hη (hm n))
      (step_mono (c n) η _ (hc n) hη ih)

/-- Coupled idealized update for a finite set of shared primitives.
    K is the nonnegative matrix of normalized independent evidence gains. -/
def networkStep {I : Type*} [Fintype I] (K : I → I → ℝ)
    (a : I → ℝ) (i : I) : ℝ :=
  step 1 (∑ j, K i j * a j)

/-- A nonnegative eigenvector supplies a scalar lower envelope. Its
    entries must be at most one. No Perron eigenvector existence is assumed. -/
theorem network_lower {I : Type*} [Fintype I]
    (K : I → I → ℝ) (v a : I → ℝ) (r t : ℝ)
    (hK : ∀ i j, 0 ≤ K i j)
    (hv : ∀ i, 0 ≤ v i) (hv1 : ∀ i, v i ≤ 1)
    (hr : 0 ≤ r) (ht : 0 ≤ t)
    (heigen : ∀ i, (∑ j, K i j * v j) = r * v i)
    (ha : ∀ i, t * v i ≤ a i) (i : I) :
    step r t * v i ≤ networkStep K a i := by
  have hn : 0 ≤ r * t * v i := mul_nonneg (mul_nonneg hr ht) (hv i)
  have hs : r * t * v i ≤ ∑ j, K i j * a j := by
    calc
      r * t * v i = t * (∑ j, K i j * v j) := by rw [heigen i]; ring
      _ = ∑ j, K i j * (t * v j) := by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro j hj
        ring
      _ ≤ _ := Finset.sum_le_sum (fun j _ =>
        mul_le_mul_of_nonneg_left (ha j) (hK i j))
  have hp : 0 < 1 + r * t := by positivity
  have hq : 0 < 1 + r * t * v i := by linarith
  have hd : 1 + r * t * v i ≤ 1 + r * t := by
    nlinarith [mul_le_mul_of_nonneg_left (hv1 i) (mul_nonneg hr ht)]
  calc
    step r t * v i = (r * t * v i) / (1 + r * t) := by unfold step; ring
    _ ≤ (r * t * v i) / (1 + r * t * v i) := by
      exact (div_le_div_iff₀ hp hq).2 (mul_le_mul_of_nonneg_left hd hn)
    _ = step 1 (r * t * v i) := by simp [step]
    _ ≤ networkStep K a i := step_mono 1 _ _ (by norm_num) hn hs

/-- A strictly positive lower envelope can sustain discovery across
    arbitrarily many idealized rounds. -/
def networkTrajectory {I : Type*} [Fintype I]
    (K : I → I → ℝ) (a₀ : I → ℝ) : ℕ → I → ℝ
  | 0 => a₀
  | n + 1 => networkStep K (networkTrajectory K a₀ n)

theorem network_invariant {I : Type*} [Fintype I]
    (K : I → I → ℝ) (v a₀ : I → ℝ) (r η : ℝ)
    (hK : ∀ i j, 0 ≤ K i j)
    (hv : ∀ i, 0 ≤ v i) (hv1 : ∀ i, v i ≤ 1)
    (hr : 0 ≤ r) (hη : 0 ≤ η)
    (heigen : ∀ i, (∑ j, K i j * v j) = r * v i)
    (hm : 1 ≤ r * (1-η))
    (hinit : ∀ i, η * v i ≤ a₀ i) :
    ∀ n i, η * v i ≤ networkTrajectory K a₀ n i := by
  intro n
  induction n with
  | zero => exact hinit
  | succ n ih =>
    intro i
    change η * v i ≤ networkStep K (networkTrajectory K a₀ n) i
    exact le_trans (mul_le_mul_of_nonneg_right
      (step_ge_of_margin r η hr hη hm) (hv i))
      (network_lower K v (networkTrajectory K a₀ n) r η
        hK hv hv1 hr hη heigen ih i)

/-- Conversely, the linear envelope bounds every subcritical update.
    If r < 1 and a₀ ≤ t v, the resulting bound t r^n v tends to zero. -/
theorem network_upper {I : Type*} [Fintype I]
    (K : I → I → ℝ) (v a : I → ℝ) (r t : ℝ)
    (hK : ∀ i j, 0 ≤ K i j) (ha0 : ∀ i, 0 ≤ a i)
    (heigen : ∀ i, (∑ j, K i j * v j) = r * v i)
    (ha : ∀ i, a i ≤ t * v i) (i : I) :
    networkStep K a i ≤ r * t * v i := by
  have hs : (∑ j, K i j * a j) ≤ r * t * v i := by
    calc
      (∑ j, K i j * a j) ≤ ∑ j, K i j * (t * v j) :=
        Finset.sum_le_sum (fun j _ => mul_le_mul_of_nonneg_left (ha j) (hK i j))
      _ = t * (∑ j, K i j * v j) := by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro j hj
        ring
      _ = r * t * v i := by rw [heigen i]; ring
  have hn : 0 ≤ ∑ j, K i j * a j :=
    Finset.sum_nonneg (fun j _ => mul_nonneg (hK i j) (ha0 j))
  unfold networkStep
  have hstep : step 1 (∑ j, K i j * a j) ≤ ∑ j, K i j * a j := by
    simpa only [one_mul] using (step_le_linear 1 (∑ j, K i j * a j) (by norm_num) hn)
  exact hstep.trans hs

theorem network_geometric_upper {I : Type*} [Fintype I]
    (K : I → I → ℝ) (v a₀ : I → ℝ) (r t : ℝ)
    (hK : ∀ i j, 0 ≤ K i j)
    (heigen : ∀ i, (∑ j, K i j * v j) = r * v i)
    (hinit0 : ∀ i, 0 ≤ a₀ i) (hinit : ∀ i, a₀ i ≤ t * v i) :
    ∀ n i, 0 ≤ networkTrajectory K a₀ n i ∧
      networkTrajectory K a₀ n i ≤ (t * r ^ n) * v i := by
  intro n
  induction n with
  | zero =>
    intro i
    exact ⟨hinit0 i, by simpa [networkTrajectory] using hinit i⟩
  | succ n ih =>
    intro i
    change 0 ≤ networkStep K (networkTrajectory K a₀ n) i ∧
      networkStep K (networkTrajectory K a₀ n) i ≤ (t * r ^ (n+1)) * v i
    have hlo : ∀ j, 0 ≤ networkTrajectory K a₀ n j := fun j => (ih j).1
    have hup : ∀ j, networkTrajectory K a₀ n j ≤ (t * r^n) * v j :=
      fun j => (ih j).2
    constructor
    · unfold networkStep
      exact step_nonneg 1 _ (by norm_num)
        (Finset.sum_nonneg (fun j _ => mul_nonneg (hK i j) (hlo j)))
    · calc
        networkStep K (networkTrajectory K a₀ n) i ≤ r * (t * r^n) * v i :=
          network_upper K v _ r (t * r^n) hK hlo heigen hup i
        _ = (t * r^(n+1)) * v i := by rw [pow_succ]; ring

end SelfAbstraction.Propagation
