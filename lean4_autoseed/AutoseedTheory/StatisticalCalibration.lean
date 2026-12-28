import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Sort
import Mathlib.Tactic

/-!
# Section 4: Exact Finite-Sample Statistical Calibration, Exchangeability & Zero-Discovery Rules

Formalises the exact finite-sample combinatorial guarantee underlying Autoseed's empirical
max-statistic calibration (applicable to adaptive feature selection, recursive stopping,
multiple testing, and dependent data whenever the IDENTICAL pipeline runs on observed + `R`
exchangeable null datasets):

  1. **Theorem 4.1 (`empPValue_rank_fwer_bound`):** For ANY `R : ℕ`, ANY real scores
     `T : Fin (R + 1) → ℝ` (arbitrary ties allowed!), and ANY significance level `α ≥ 0`,
     at most `⌊α * (R + 1)⌋` indices out of `R + 1` can satisfy `empPValue T i ≤ α`.
     Under exchangeability of `(T_obs, T_1, …, T_R)`, this yields exact finite-sample
     `FWER ≤ ⌊α*(R+1)⌋ / (R+1) ≤ α` with ZERO asymptotic approximations!
  2. **Theorem 4.2 (`min_replicates_required`):** If `α * (R + 1) < 1`, NO index can EVER
     satisfy `empPValue T i ≤ α` (formally proving why `R = 15, α = 0.05` has zero power!).
  3. **Theorem 4.3 (`silent_fallback_destroys_fwer`):** Silently promoting an unsupported
     fallback candidate whenever all candidates fail `p ≤ α` raises pure-null FWER to `1` (`100%`).
-/

namespace AutoseedTheory

/-- Exact empirical upper-tail p-value of index `i` among `R + 1` exchangeable max-statistics
`T : Fin (R + 1) → ℝ` (counting `i` itself, i.e., `(1 + #{j ≠ i : T j ≥ T i}) / (R + 1)`). -/
noncomputable def empPValue {R : ℕ} (T : Fin (R + 1) → ℝ) (i : Fin (R + 1)) : ℝ :=
  ((Finset.univ.filter (fun j => T i ≤ T j)).card : ℝ) / (R + 1 : ℝ)

/-- Every empirical p-value is strictly at least `1 / (R + 1)` (since `T i ≤ T i`). -/
theorem empPValue_ge_inv {R : ℕ} (T : Fin (R + 1) → ℝ) (i : Fin (R + 1)) :
    (1 : ℝ) / (R + 1 : ℝ) ≤ empPValue T i := by
  unfold empPValue
  have hpos : (0 : ℝ) < (R + 1 : ℝ) := by positivity
  apply div_le_div_of_nonneg_right _ (le_of_lt hpos)
  have hmem : i ∈ Finset.univ.filter (fun j => T i ≤ T j) := by simp
  have h1 : 1 ≤ (Finset.univ.filter (fun j => T i ≤ T j)).card :=
    Finset.card_pos.mpr ⟨i, hmem⟩
  exact_mod_cast h1

/-- **Theorem 4.1 (Exact Finite-Sample Rank-FWER Bound — Arbitrary Ties Allowed!):**
For ANY `R : ℕ`, ANY vector `T : Fin (R + 1) → ℝ` (representing observed + `R` exchangeable null
max-statistics from the IDENTICAL adaptive pipeline), and ANY `α ≥ 0`, the fraction of indices
satisfying `empPValue T i ≤ α` is **strictly at most `α`** (in fact `card ≤ α * (R + 1)`):
  `(#{i : Fin (R + 1) | empPValue T i ≤ α} : ℝ) / (R + 1) ≤ α`.

*Proof idea:* Let `S = {i | empPValue T i ≤ α}`. If `S` is empty the bound is trivial (`0 ≤ α`).
Otherwise let `i₀ ∈ S` be an element of `S` minimizing `T i₀`. Then for EVERY `j ∈ S`,
`T i₀ ≤ T j`, so `S ⊆ {j | T i₀ ≤ T j}`, hence `|S| ≤ |{j | T i₀ ≤ T j}| ≤ α * (R + 1)`!
Zero asymptotics, handles arbitrary ties identically, and holds for ANY adaptive search pipeline! -/
theorem empPValue_rank_fwer_bound {R : ℕ} (T : Fin (R + 1) → ℝ) {α : ℝ} (hα : 0 ≤ α) :
    ((Finset.univ.filter (fun i => empPValue T i ≤ α)).card : ℝ) / (R + 1 : ℝ) ≤ α := by
  set S := Finset.univ.filter (fun i : Fin (R + 1) => empPValue T i ≤ α)
  have hpos : (0 : ℝ) < (R + 1 : ℝ) := by positivity
  by_cases hne : S.Nonempty
  · -- Pick i0 ∈ S achieving the minimum of T on S
    obtain ⟨i0, hi0S, hmin⟩ := Finset.exists_min_image S T hne
    have hsub : S ⊆ Finset.univ.filter (fun j => T i0 ≤ T j) := by
      intro j hj
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ j, hmin j hj⟩
    have hcard : S.card ≤ (Finset.univ.filter (fun j => T i0 ≤ T j)).card :=
      Finset.card_le_card hsub
    have hp0 : empPValue T i0 ≤ α := (Finset.mem_filter.mp hi0S).2
    calc (S.card : ℝ) / (R + 1 : ℝ)
        ≤ ((Finset.univ.filter (fun j => T i0 ≤ T j)).card : ℝ) / (R + 1 : ℝ) := by
          apply div_le_div_of_nonneg_right _ (le_of_lt hpos)
          exact_mod_cast hcard
      _ = empPValue T i0 := rfl
      _ ≤ α := hp0
  · rw [Finset.not_nonempty_iff_eq_empty.mp hne]
    simp [hα]

/-- **Theorem 4.2 (Minimum Null Replicates Necessary for Non-Zero Power):**
If `α * (R + 1) < 1` (e.g. `R = 15, α = 0.05` → `0.80 < 1`), then NO index can EVER pass
`empPValue T i ≤ α`! Consequently, achieving significance at level `α` strictly requires
`R ≥ ⌈1/α⌉ - 1` (e.g. `R ≥ 19` for `α = 0.05`). -/
theorem min_replicates_required {R : ℕ} (T : Fin (R + 1) → ℝ) {α : ℝ}
    (hsmall : α * (R + 1 : ℝ) < 1) (i : Fin (R + 1)) :
    α < empPValue T i := by
  have hpos : (0 : ℝ) < (R + 1 : ℝ) := by positivity
  have hinv := empPValue_ge_inv T i
  have hlt : α < (1 : ℝ) / (R + 1 : ℝ) := (lt_div_iff₀ hpos).mpr hsmall
  exact lt_of_lt_of_le hlt hinv

/-- **Theorem 4.3 (Silent Fallback Promotion Destroys FWER Control):**
Consider any discovery decision rule `emits : Fin (R + 1) → Bool` over `R + 1` exchangeable
pure-null realizations. If an algorithm silently promotes a fallback candidate whenever no
candidate is significant (`∀ i, emits i = true`), its exact pure-null FWER is `1` (`100%`),
strictly violating ANY non-trivial target level `α < 1`. Allowing zero discoveries is therefore
mathematically mandatory for valid calibration. -/
theorem silent_fallback_destroys_fwer {R : ℕ} (emits : Fin (R + 1) → Bool)
    (hfallback : ∀ i, emits i = true) {α : ℝ} (hα : α < 1) :
    α < ((Finset.univ.filter (fun i => emits i = true)).card : ℝ) / (R + 1 : ℝ) := by
  have hpos : (0 : ℝ) < (R + 1 : ℝ) := by positivity
  have hall : Finset.univ.filter (fun i : Fin (R + 1) => emits i = true) = Finset.univ := by
    ext i; simp [hfallback i]
  rw [hall, Finset.card_univ, Fintype.card_fin]
  have heq : ((R + 1 : ℕ) : ℝ) / (R + 1 : ℝ) = 1 := by
    push_cast; exact div_self (ne_of_gt hpos)
  rw [heq]
  exact hα

end AutoseedTheory
