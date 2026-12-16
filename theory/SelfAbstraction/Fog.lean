import Mathlib

namespace SelfAbstraction.Fog

/-- The exact one-coordinate squared-loss problem after orthogonal projection.
    s is the residual inner product against a unit-norm candidate. -/
def loss (base s w : ℝ) : ℝ := base - 2 * s * w + w ^ 2

theorem loss_complete_square (base s w : ℝ) :
    loss base s w = base - s ^ 2 + (w - s) ^ 2 := by
  unfold loss
  ring

theorem coordinate_minimum (base s w : ℝ) :
    loss base s s ≤ loss base s w := by
  rw [loss_complete_square base s s, loss_complete_square base s w]
  nlinarith [sq_nonneg (w - s)]

/-- With s = sigma*z, the exact raw SSE decrease is sigma² z². -/
theorem raw_decrease (base sigma z : ℝ) :
    base - loss base (sigma * z) (sigma * z) = sigma ^ 2 * z ^ 2 := by
  unfold loss
  ring

def gain (variance evidence : ℝ) : ℝ := variance * evidence

/-- An interval separation theorem: all null candidates in the specified
    evidence band beat the true candidate in unweighted loss. -/
theorem fog_order (vTrue vNull eTrue eNull upperTrue lowerNull : ℝ)
    (hvt : 0 ≤ vTrue) (hvn : 0 ≤ vNull)
    (ht : eTrue ≤ upperTrue) (hn : lowerNull ≤ eNull)
    (hgap : vTrue * upperTrue < vNull * lowerNull) :
    gain vTrue eTrue < gain vNull eNull := by
  unfold gain
  exact lt_of_le_of_lt (mul_le_mul_of_nonneg_left ht hvt)
    (lt_of_lt_of_le hgap (mul_le_mul_of_nonneg_left hn hvn))

/-- Every maximum-gain step must be false while a higher-scoring
    available null remains. In an orthogonal dictionary the unused
    gains are unchanged by fitting earlier columns. -/
theorem greedy_stuck {F : Type*} (truth available : F → Prop)
    (raw : F → ℝ) (pick : F)
    (hmax : ∀ f, available f → raw f ≤ raw pick)
    (hnull : ∃ j, available j ∧ ¬ truth j)
    (hsep : ∀ i j, truth i → ¬ truth j → raw i < raw j) :
    ¬ truth pick := by
  intro hp
  obtain ⟨j, hj, hn⟩ := hnull
  exact (not_lt_of_ge (hmax j hj)) (hsep pick j hp hn)

/-- Discovery and confirmation thresholds recover exactly the true
    support on the separation event; no population truth used by rule. -/
theorem evidence_support {F : Type*} (truth : F → Prop)
    (discovery confirm : F → ℝ) (threshold : ℝ)
    (htrue : ∀ f, truth f → threshold ≤ discovery f ∧ threshold ≤ confirm f)
    (hfalse : ∀ f, ¬ truth f → discovery f < threshold ∨ confirm f < threshold)
    (f : F) :
    (threshold ≤ discovery f ∧ threshold ≤ confirm f) ↔ truth f := by
  constructor
  · intro h
    by_contra hn
    rcases hfalse f hn with hd | hc
    · exact (not_lt_of_ge h.1) hd
    · exact (not_lt_of_ge h.2) hc
  · exact htrue f

/-- Removing the noise variance from ranking removes this source of fog. -/
theorem weighted_gain (v e : ℝ) (hv : v ≠ 0) :
    gain v e / v = e := by
  unfold gain
  field_simp

/-- A concrete event: true Z in [4,8], null |Z| > .8 but < 4,
    noise SDs 1 and 10.  Evidence squares are used in the theorem. -/
theorem numerical_fog (et en : ℝ)
    (ht : et ≤ 64) (hn : (16 : ℝ) / 25 < en) :
    gain 1 et < gain 100 en := by
  unfold gain
  linarith

theorem absent_true_risk (beta noiseRisk : ℝ) (hn : 0 ≤ noiseRisk) :
    beta ^ 2 ≤ beta ^ 2 + noiseRisk := by linarith

/-- A blocking set of K nulls outranks all genuine candidates. For any
    greedy step before K distinct selections, a blocker remains available.
    Orthogonality ensures the raw gains are unchanged along the path. -/
theorem budget_stuck {F : Type*} [DecidableEq F]
    (truth : F → Prop) (raw : F → ℝ) (pick : F)
    (blockers chosen : Finset F)
    (hbudget : chosen.card < blockers.card)
    (hsep : ∀ i j, truth i → j ∈ blockers → raw i < raw j)
    (hmax : ∀ j, j ∉ chosen → raw j ≤ raw pick) :
    ¬ truth pick := by
  intro ht
  have hsub : blockers ⊆ chosen := by
    intro j hj
    by_contra hn
    exact (not_lt_of_ge (hmax j hn)) (hsep pick j ht hj)
  exact (not_lt_of_ge (Finset.card_le_card hsub)) hbudget

end SelfAbstraction.Fog
