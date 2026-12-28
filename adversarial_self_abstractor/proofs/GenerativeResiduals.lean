/-!
# Compiler-Verified Lean 4 Proofs — Generative Residual Theory

Pure Lean 4 (Lean 4.37.1), zero external dependencies, zero `sorry`, standard axioms only.

Formalizes the four exact mathematical differences between **generative residuals**
(pitting a generative black box `G_E2E` against an interpretable Boltzmann generator `G_bio`
via a discriminator/critic `D`) and **supervised regression residuals** (`y - f_bio(x)`):

  1. **Two-Triangle Log-Density-Ratio Identity** (`two_triangle_log_ratio_identity`,
     `faithful_e2e_recovers_true_physics`, `e2e_artifact_creates_spurious_positive_residual`):
     `log(p_E2E / p_bio) = log(p_data / p_bio) - log(p_data / p_E2E)`.
     Where `G_E2E` matches `p_data`, the critic residual equals the exact missing physics;
     where `G_E2E` hallucinates, raw E2E-vs-bio extraction has a spurious positive residual
     even when `G_bio` is already exact — proving the need for real-fidelity weighting or
     a real-data validation gate.

  2. **Global Partition-Function Recoil & Tilting Overshoot**
     (`partition_recoil_strict_on_unmatched_support`, `tilting_overshoot_reduces_target_likelihood`):
     Unlike local additive regression updates, exponentially tilting `G_bio` on an active
     region `A` (`k > 1`) strictly steals normalized probability mass from every outside
     state `B` via the partition function `Z(k) = k * wA + wB`; overshooting `k` past the
     exact equilibrium tilt `k*` strictly lowers target log-likelihood.

  3. **Two-Sided Attraction / Repulsion Irreducibility**
     (`onesided_e2e_residual_blind_to_hallucinated_repulsion`):
     A one-sided extractor inspecting only `G_E2E` samples (even with exact critic scores
     on every `G_E2E` sample) is mathematically blind to WHICH forbidden states `G_bio` is
     hallucinating (`s*(x) < 0` on `x ~ G_bio`). Two-sided signed weighting is irreducible.

  4. **Support Mismatch & Bounded JS/Softplus Weights vs. Exploding Density Ratio**
     (`bounded_js_weight_vs_exploding_density_ratio`):
     The signed JS/TV critic weight `(p - q) / (p + q)` satisfies `|p - q| ≤ p + q` uniformly
     even under zero overlap (`q = 0`), whereas the raw importance ratio `p / q` exceeds any
     arbitrary finite ceiling `M`.
-/

namespace GenerativeResiduals

-- ============================================================================
-- PART 1: Two-Triangle Log-Density-Ratio Identity
-- ============================================================================

/-- **Theorem 1a (Exact Two-Triangle Telescoping Identity):**
    In log-density space (exact integers at any fixed finite bit resolution):
      `(L_E2E - L_bio) = (L_data - L_bio) - (L_data - L_E2E)`. -/
theorem two_triangle_log_ratio_identity (lData lE2E lBio : Int) :
    lE2E - lBio = (lData - lBio) - (lData - lE2E) := by
  omega

/-- **Theorem 1b (Faithful E2E Recovers Exact Missing Physics):**
    On any region where `G_E2E` matches the true data distribution (`lData = lE2E`),
    the critic log-odds residual equals the exact missing physical potential `lData - lBio`. -/
theorem faithful_e2e_recovers_true_physics (lData lE2E lBio : Int)
    (hFaithful : lData = lE2E) :
    lE2E - lBio = lData - lBio := by
  omega

/-- **Theorem 1c (E2E Artifact Contamination):**
    On any region where `G_bio` is already exact (`lBio = lData`) yet `G_E2E` hallucinates
    excess density (`lData < lE2E`), the raw E2E-vs-bio critic exhibits a strictly positive
    spurious residual (`0 < lE2E - lBio`). Hence real-fidelity weighting (`|lData - lE2E| ≈ 0`)
    or a real-data validation gate is strictly required. -/
theorem e2e_artifact_creates_spurious_positive_residual (lData lE2E lBio : Int)
    (hBioExact : lBio = lData) (hHalluc : lData < lE2E) :
    0 < lE2E - lBio := by
  omega

-- ============================================================================
-- PART 2: Global Partition-Function Recoil & Tilting Overshoot
-- ============================================================================

/-- **Theorem 2a (Global Partition-Function Recoil):**
    Boosting an under-represented region `A` (unnormalized mass `wA > 0`) by exponential
    tilt factor `k > 1` increases the partition function from `Z_old = wA + wB` to
    `Z_new = k * wA + wB`, strictly decreasing the normalized probability of every
    non-empty outside state `B` (`wB / Z_new < wB / Z_old`, exact cross-multiplied form). -/
theorem partition_recoil_strict_on_unmatched_support (wA wB k : Nat)
    (hA : 0 < wA) (hB : 0 < wB) (hk : 1 < k) :
    wB * (wA + wB) < wB * (k * wA + wB) := by
  have hZ : wA + wB < k * wA + wB := by
    have hmul : wA < k * wA := by
      calc wA = 1 * wA := (Nat.one_mul wA).symm
        _ < k * wA := Nat.mul_lt_mul_of_pos_right hk hA
    omega
  exact Nat.mul_lt_mul_of_pos_left hZ hB

/-- **Theorem 2b (Partition-Recoil Overshoot Strictly Hurts Target Likelihood):**
    Suppose target `p_BB` places equal mass `(1/2, 1/2)` on `(A, B)`, while `p_bio` starts at
    `(1/4, 3/4)` (unnormalized `(1, 3)`). Exponentially tilting `A` by factor `k > 0` yields
    normalized probabilities `p_k(A) = k / (k + 3)` and `p_k(B) = 3 / (k + 3)`, with
    target likelihood product `p_k(A) * p_k(B) = 3k / (k + 3)^2`.
    At the exact equilibrium `k* = 3`, this achieves its unique maximum `1/4`; ANY tilt
    `k ≠ 3` (including overshooting `k > 3` from ignoring partition recoil!) yields
    strictly lower target likelihood: `4 * (3 * k) < (k + 3)^2`. -/
theorem tilting_overshoot_reduces_target_likelihood (k : Int) (hne : k ≠ 3) :
    4 * (3 * k) < (k + 3) * (k + 3) := by
  have hdiff : (k + 3) * (k + 3) - 4 * (3 * k) = (k - 3) * (k - 3) := by
    have h1 : (k + 3) * (k + 3) = k * k + 6 * k + 9 := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]; omega
    have h2 : (k - 3) * (k - 3) = k * k - 6 * k + 9 := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]; omega
    omega
  have hpos : 0 < (k - 3) * (k - 3) := by
    have hne0 : k - 3 ≠ 0 := by omega
    rcases Int.lt_or_gt_of_ne hne0 with hlt | hgt
    · have hneg : 0 < -(k - 3) := by omega
      have hsq := Int.mul_pos hneg hneg
      have heq : (-(k - 3)) * (-(k - 3)) = (k - 3) * (k - 3) := Int.neg_mul_neg (k - 3) (k - 3)
      omega
    · exact Int.mul_pos hgt hgt
  omega

-- ============================================================================
-- PART 3: Two-Sided Attraction / Repulsion Irreducibility
-- ============================================================================

/-- Three physical states: `0` = valid configuration, `1` = forbidden clash A, `2` = forbidden clash B. -/
def pBB_validOnly : Fin 3 → Nat
  | ⟨0, _⟩ => 2
  | ⟨1, _⟩ => 0
  | ⟨2, _⟩ => 0

def pBio_hallucClash1 : Fin 3 → Nat
  | ⟨0, _⟩ => 1
  | ⟨1, _⟩ => 1
  | ⟨2, _⟩ => 0

def pBio_hallucClash2 : Fin 3 → Nat
  | ⟨0, _⟩ => 1
  | ⟨1, _⟩ => 0
  | ⟨2, _⟩ => 1

/-- **Theorem 3 (One-Sided Positive Residual Extraction Is Blind to Hallucinated Repulsions):**
    Two distinct broken biophysical models `pBio_hallucClash1` (hallucinates state `1`) and
    `pBio_hallucClash2` (hallucinates state `2`) assign IDENTICAL probability mass on EVERY
    state in the support of `G_E2E` (`pBB_validOnly x > 0`). Therefore:
    1. Every one-sided extractor `oneSided` that reads `G_bio` only on `G_E2E` samples outputs
       the exact same result for both models (cannot identify which forbidden clash to repel);
    2. Inspecting the negative-residual side (`x ~ G_bio` with `pBB x = 0 < pBio x`)
       immediately separates them (`pBio_hallucClash1 1 ≠ pBio_hallucClash2 1`). -/
theorem onesided_e2e_residual_blind_to_hallucinated_repulsion
    (oneSided : (Fin 3 → Nat) → Bool)
    (hOnlyE2ESupp : ∀ f g, (∀ x, 0 < pBB_validOnly x → f x = g x) → oneSided f = oneSided g) :
    oneSided pBio_hallucClash1 = oneSided pBio_hallucClash2 ∧
    pBio_hallucClash1 ⟨1, by omega⟩ ≠ pBio_hallucClash2 ⟨1, by omega⟩ ∧
    pBB_validOnly ⟨1, by omega⟩ = 0 := by
  refine ⟨hOnlyE2ESupp pBio_hallucClash1 pBio_hallucClash2 ?_, by decide, by decide⟩
  intro x hx
  match x with
  | ⟨0, _⟩ => rfl
  | ⟨1, _⟩ => simp [pBB_validOnly] at hx
  | ⟨2, _⟩ => simp [pBB_validOnly] at hx

-- ============================================================================
-- PART 4: Bounded JS/TV Weights vs. Exploding Raw Density Ratio
-- ============================================================================

/-- **Theorem 4 (Support Mismatch: Bounded Critic Weight vs. Unbounded Importance Ratio):**
    1. For ALL non-negative densities `p, q : Nat` (including zero overlap `q = 0`!), the
       signed JS/TV critic weight `(p - q) / (p + q)` has numerator bounded in magnitude by
       its denominator: `|p - q| ≤ p + q` (equivalently `|2 D(x) - 1| ≤ 1`).
    2. In contrast, for ANY finite bound `M : Nat`, there exist positive densities `p, q > 0`
       whose raw importance density ratio `p / q` strictly exceeds `M` (`M * q < p`). -/
theorem bounded_js_weight_vs_exploding_density_ratio :
    (∀ p q : Nat, (if p ≥ q then p - q else q - p) ≤ p + q) ∧
    (∀ M : Nat, ∃ p q : Nat, 0 < q ∧ M * q < p) := by
  constructor
  · intro p q
    split <;> omega
  · intro M
    exact ⟨M + 1, 1, by omega, by omega⟩

end GenerativeResiduals

#print axioms GenerativeResiduals.two_triangle_log_ratio_identity
#print axioms GenerativeResiduals.faithful_e2e_recovers_true_physics
#print axioms GenerativeResiduals.e2e_artifact_creates_spurious_positive_residual
#print axioms GenerativeResiduals.partition_recoil_strict_on_unmatched_support
#print axioms GenerativeResiduals.tilting_overshoot_reduces_target_likelihood
#print axioms GenerativeResiduals.onesided_e2e_residual_blind_to_hallucinated_repulsion
#print axioms GenerativeResiduals.bounded_js_weight_vs_exploding_density_ratio
