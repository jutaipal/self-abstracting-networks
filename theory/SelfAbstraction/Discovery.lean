import SelfAbstraction.Propagation

open scoped BigOperators

noncomputable section

namespace SelfAbstraction.Discovery

/-- Algebraic separation window for a rectangular rank-one Gaussian
    signal: lambda = c*n and lambda²/(m*n) <= delta. The likelihood-ratio
    and Gaussian probability results using this ratio are separate. -/
theorem rectangular_window (m n c lam delta : ℝ)
    (hm : 0 < m) (hn : 0 < n)
    (hl : lam = c*n) (hwindow : c^2*n ≤ delta*m) :
    lam^2/(m*n) ≤ delta := by
  apply (div_le_iff₀ (mul_pos hm hn)).2
  rw [hl]
  nlinarith [mul_le_mul_of_nonneg_right hwindow hn.le]

/-- Deterministic good-event certificate for one Gaussian query.
    s is its signed parallel component and q its orthogonal squared norm.
    The assumptions can be enforced probabilistically by concentration. -/
theorem alignment_margin (s smin q qmax eta : ℝ)
    (hmin : 0 < smin) (hs : smin ≤ s)
    (hq0 : 0 ≤ q) (hq : q ≤ qmax)
    (he0 : 0 ≤ eta) (he1 : eta ≤ 1)
    (hmargin : eta*qmax ≤ (1-eta)*smin^2) :
    eta ≤ s^2/(s^2+q) := by
  have hss : smin^2 ≤ s^2 := by
    nlinarith [mul_nonneg (sub_nonneg.mpr hs) (show 0 ≤ s+smin by linarith)]
  have hd : 0 < s^2+q := by
    nlinarith [mul_pos hmin hmin]
  apply (le_div_iff₀ hd).2
  have h1 := mul_le_mul_of_nonneg_left hq he0
  have h2 := mul_le_mul_of_nonneg_left hss (sub_nonneg.mpr he1)
  nlinarith

/-- For independent whitened inputs, the optimal coefficient of a
    rank-one bilinear predictor captures squared alignment a*b.
    Here w is population importance; a,b are squared alignments.
    This lemma bounds the residual population risk once these identities
    and a uniform alignment margin hold. -/
theorem bilinear_risk_bound {I : Type*} [Fintype I]
    (w a b : I → ℝ) (eta : ℝ)
    (hw : ∀ i, 0 ≤ w i) (he : 0 ≤ eta)
    (ha : ∀ i, eta ≤ a i) (hb : ∀ i, eta ≤ b i) :
    (∑ i, w i * (1-a i*b i)) ≤ (1-eta^2)*(∑ i, w i) := by
  calc
    (∑ i, w i*(1-a i*b i)) ≤ ∑ i, w i*(1-eta^2) := by
      apply Finset.sum_le_sum
      intro i hi
      have hp : eta*eta ≤ a i*b i :=
        mul_le_mul (ha i) (hb i) he (he.trans (ha i))
      exact mul_le_mul_of_nonneg_left (by nlinarith) (hw i)
    _ = (1-eta^2)*(∑ i, w i) := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i hi
      ring

/-- Combine the deterministic propagation theorem with a population
    risk certificate for the decoded chain. This does not prove the
    independent Gaussian limit or a stochastic detection theorem. -/
theorem chain_risk_bound (L : ℕ) (w : Fin L → ℝ)
    (c : ℕ → ℝ) (a0 eta : ℝ)
    (hw : ∀ i, 0 ≤ w i) (he : 0 ≤ eta)
    (hinit : eta ≤ a0) (hc : ∀ n, 0 ≤ c n)
    (hm : ∀ n, 1 ≤ c n*(1-eta)) :
    (∑ i : Fin L, w i *
        (1-Propagation.trajectory c a0 i.val *
          Propagation.trajectory c a0 (i.val+1))) ≤
      (1-eta^2)*(∑ i : Fin L, w i) := by
  have h := Propagation.scalar_chain_invariant c a0 eta he hinit hc hm
  exact bilinear_risk_bound w
    (fun i => Propagation.trajectory c a0 i.val)
    (fun i => Propagation.trajectory c a0 (i.val+1))
    eta hw he (fun i => h i.val) (fun i => h (i.val+1))

end SelfAbstraction.Discovery
