import SelfAbstraction.Discovery

noncomputable section

namespace SelfAbstraction.Collective

/-- Variational certificate for recovering an abstraction from a pooled
    quadratic score. The error bound must hold uniformly over the candidate
    family. In a matrix problem it follows from an operator norm bound. -/
theorem pooled_alignment {I : Type*}
    (signal eps : ℝ) (align err : I → ℝ) (truth pick : I)
    (hs : 0 < signal) (htruth : align truth = 1)
    (hl : -eps ≤ err truth) (hu : err pick ≤ eps)
    (hmax : signal * align truth + err truth ≤
      signal * align pick + err pick) :
    1 - 2*eps/signal ≤ align pick := by
  rw [htruth] at hmax
  apply (sub_le_iff_le_add).2
  have hb : signal * (1-align pick) ≤ 2*eps := by linarith
  have hd : 1-align pick ≤ 2*eps/signal := by
    apply (le_div_iff₀ hs).2
    nlinarith only [hb]
  linarith

/-- An explicit nonempty scaling window, with equal ambient dimensions.
    d=D^8, lambda=D^6, K=D^3. These are algebraic identities;
    the statistical meaning is proved separately in the analytical note. -/
theorem guided_window (D : ℝ) (hD : 0 < D) :
    D^3 * D^6 / D^8 = D ∧
    D^3 * (D^6)^2 / (D^8)^2 = 1/D := by
  constructor <;> field_simp [ne_of_gt hD] <;> ring

/-- Pooling a larger group establishes the first abstraction without
    an individually strong matrix. The two ratios are the signal to
    covariance-noise scale and the signal to cross-term variance scale. -/
theorem anchorless_window (D : ℝ) (hD : 0 < D) :
    D^6 * (D^6)^2 / (D^8)^2 = D^2 ∧
    D^6 * D^6 / D^8 = D^4 := by
  constructor <;> field_simp [ne_of_gt hD] <;> ring

/-- Two-sided replicated acceptance cannot reject a true candidate
    whose conditional mean is sufficiently far from zero, provided
    the realized absolute noise is bounded. -/
theorem confirmation_margin (mu noise threshold eps : ℝ)
    (hmu : threshold + eps ≤ |mu|)
    (hn : |noise| ≤ eps) :
    threshold ≤ |mu + noise| := by
  have ht : |mu| ≤ |mu + noise| + |noise| := by
    calc
      |mu| = |(mu + noise) + (-noise)| := by
        congr 1
        ring
      _ ≤ |mu + noise| + |-noise| := abs_add_le _ _
      _ = |mu + noise| + |noise| := by rw [abs_neg]
  linarith

end SelfAbstraction.Collective
