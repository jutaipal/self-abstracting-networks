/-!
# Compiler-Verified Lean 4 Theory: Finite-Resource Value of Directing, Impossibility of Fixed X-Only Critics, and Pareto Consolidation in H-ASA

Pure Lean 4 (Lean 4.16.0), zero external dependencies, zero `sorry`, standard axioms only.

Directly addresses the independent design review of `ParallelEKITheory.lean` Theorem 10
(which proved union coverage by construction) by formalizing the actual **finite-resource
conditions** under which hierarchical directing provides an advantage — and when it loses:

## Part 1 — Finite-Resource Value of Directing (`V`) & Overhead-Regret Law
  1. `ideal_value_of_directing_nonneg` — Exact finite proof of
       `V = ∑_d w(d) * max_a G(d, a) - max_a ∑_d w(d) * G(d, a) ≥ 0`.
  2. `value_of_directing_zero_when_single_action_dominates` — Whenever one fixed action `a*`
     is optimal across all diagnostic states, `V = 0`, and ANY positive directing/consolidation
     overhead `c_dir > 0` makes hierarchy **strictly worse** than the fixed action!
  3. `learned_director_finite_resource_threshold` — **Exact Necessary & Sufficient Advantage Law:**
     For any learned director `π` with estimation regret `ε(π) ≥ 0` and directing+consolidation
     overhead `c_dir ≥ 0`:
       `net(π) - net(best_fixed) = V - ε(π) - c_dir`.
     Thus hierarchy beats the best fixed policy **iff** `c_dir + ε(π) < V`, and strictly loses
     whenever `V < c_dir + ε(π)`.
  4. `stop_action_protects_against_noise_loss` — Including `stop` (`G(d, stop) = 0`) guarantees
     nonnegative optimal value, whereas an always-intervene fixed policy suffers strictly
     negative net value on pure-noise tasks.

## Part 2 — Impossibility of Fixed X-Only Residual Thresholds (Hidden-Sign `Z` Two-World Law)
  5. `fixed_X_critic_indistinguishable_worlds` — Formalizes the exact hidden-sign `Z` vs.
     pure-noise counterexample: World 1 (`Y = Z`, external source `Z` explains 100%) and
     World 2 (`Y ⊥ (X, Z)`, pure noise) have **identical `(X, Y)` marginal distributions**
     across all `(x, y) : Bool × Bool`. Therefore EVERY critic confined to `(X, Y)` outputs the
     exact same decision in both worlds and necessarily fails in at least one world!
  6. `matched_decoy_probe_separates_hidden_Z_from_noise` — Probing `Z` against a matched decoy
     yields exact signed agreement `+8` in World 1 vs. `0` in World 2, cleanly separating them.

## Part 3 — Parent Multi-Objective Pareto Consolidation & Leave-One-Out Pruning
  7. `scalar_collapse_drops_pareto_specialist` — When specialist `m2` improves catastrophic
     error (`cat2 < cat1`) while slightly raising MAE (`mae1 < mae2`), any single-objective
     selector discards a Pareto-optimal model; retaining the Pareto frontier preserves both.
  8. `leave_one_out_pruning_strictly_lowers_mdl` — Removing a contribution that does not
     improve held-out loss (`R_without ≤ R_with`) while saving complexity (`L_without < L_with`)
     strictly improves Two-Part MDL (`R_without + L_without < R_with + L_with`).
-/

namespace HASADirectingTheory

/-! ## Part 1: Finite-Resource Value of Directing `V` & Overhead-Regret Law -/

/-- Exact integer sum over `Fin N`. -/
def finSum : {N : Nat} → (Fin N → Int) → Int
  | 0, _     => 0
  | _ + 1, f => finSum (fun i => f i.castSucc) + f (Fin.last _)

/-- Exact maximum of `f : Fin (A + 1) → Int` over a non-empty finite action set. -/
def finMax : {A : Nat} → (Fin (A + 1) → Int) → Int
  | 0, f     => f ⟨0, Nat.zero_lt_succ 0⟩
  | _ + 1, f => max (finMax (fun i => f i.castSucc)) (f (Fin.last _))

private theorem finSum_add {N : Nat} (f g : Fin N → Int) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction N with
  | zero => rfl
  | succ n ih =>
    dsimp [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

private theorem finSum_sub {N : Nat} (f g : Fin N → Int) :
    finSum (fun i => f i - g i) = finSum f - finSum g := by
  induction N with
  | zero => rfl
  | succ n ih =>
    dsimp [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

private theorem finSum_le_finSum {N : Nat} (f g : Fin N → Int) (h : ∀ i, f i ≤ g i) :
    finSum f ≤ finSum g := by
  induction N with
  | zero => exact Int.le_refl 0
  | succ n ih =>
    dsimp [finSum]
    have h1 := ih (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc)
    have h2 := h (Fin.last n)
    omega

private theorem finSum_nonneg {N : Nat} (f : Fin N → Int) (h : ∀ i, 0 ≤ f i) :
    0 ≤ finSum f := by
  induction N with
  | zero => exact Int.le_refl 0
  | succ n ih =>
    dsimp [finSum]
    have h1 := ih (fun i => f i.castSucc) (fun i => h i.castSucc)
    have h2 := h (Fin.last n)
    omega

private theorem finSum_zero {N : Nat} (f : Fin N → Int) (h : ∀ i, f i = 0) :
    finSum f = 0 := by
  induction N with
  | zero => rfl
  | succ n ih =>
    dsimp [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => h i.castSucc), h (Fin.last n)]
    rfl

theorem finMax_ge {A : Nat} (f : Fin (A + 1) → Int) (a : Fin (A + 1)) :
    f a ≤ finMax f := by
  induction A with
  | zero =>
    have h0 : a = ⟨0, Nat.zero_lt_succ 0⟩ := Fin.ext (by omega)
    rw [h0]
    exact Int.le_refl _
  | succ k ih =>
    dsimp [finMax]
    by_cases hLast : a = Fin.last (k + 1)
    · rw [hLast]; exact Int.le_max_right _ _
    · have hLt : a.val < k + 1 := by
        have h1 : a.val < k + 2 := a.isLt
        have hne : a.val ≠ k + 1 := fun hv => hLast (Fin.ext hv)
        omega
      let a' : Fin (k + 1) := ⟨a.val, hLt⟩
      have hCast : a'.castSucc = a := Fin.ext rfl
      have hSub := ih (fun i => f i.castSucc) a'
      rw [hCast] at hSub
      exact Int.le_trans hSub (Int.le_max_left _ _)

theorem finMax_le_of_all_le {A : Nat} (f : Fin (A + 1) → Int) (B : Int) (h : ∀ a, f a ≤ B) :
    finMax f ≤ B := by
  induction A with
  | zero => exact h ⟨0, Nat.zero_lt_succ 0⟩
  | succ k ih =>
    dsimp [finMax]
    have h1 := ih (fun i => f i.castSucc) (fun i => h i.castSucc)
    have h2 := h (Fin.last (k + 1))
    exact (by omega : max (finMax (fun i => f i.castSucc)) (f (Fin.last (k + 1))) ≤ B)

/-- Weighted value of a fixed action `a` across diagnostic states `Fin M`. -/
def fixedActionValue {M A : Nat} (wt : Fin M → Int) (G : Fin M → Fin (A + 1) → Int) (a : Fin (A + 1)) : Int :=
  finSum (fun d => wt d * G d a)

/-- Best fixed-action value: `max_a ∑_d wt(d) * G(d, a)`. -/
def bestFixedValue {M A : Nat} (wt : Fin M → Int) (G : Fin M → Fin (A + 1) → Int) : Int :=
  finMax (fixedActionValue wt G)

/-- Ideal oracle-director value: `∑_d wt(d) * max_a G(d, a)`. -/
def idealDirectorValue {M A : Nat} (wt : Fin M → Int) (G : Fin M → Fin (A + 1) → Int) : Int :=
  finSum (fun d => wt d * finMax (G d))

/-- **Value of Directing (`V`):** exact finite version of `E[max_a E(G_a | D)] - max_a E(G_a)`. -/
def valueOfDirecting {M A : Nat} (wt : Fin M → Int) (G : Fin M → Fin (A + 1) → Int) : Int :=
  idealDirectorValue wt G - bestFixedValue wt G

/-- Weighted value of an arbitrary learned policy `π : Fin M → Fin (A + 1)`. -/
def policyValue {M A : Nat} (wt : Fin M → Int) (G : Fin M → Fin (A + 1) → Int)
    (pi : Fin M → Fin (A + 1)) : Int :=
  finSum (fun d => wt d * G d (pi d))

/-- Estimation / suboptimality regret `ε(π) := idealDirectorValue - policyValue(π) ≥ 0`. -/
def policyRegret {M A : Nat} (wt : Fin M → Int) (G : Fin M → Fin (A + 1) → Int)
    (pi : Fin M → Fin (A + 1)) : Int :=
  idealDirectorValue wt G - policyValue wt G pi

private theorem mul_le_mul_of_nonneg_left_int {w x y : Int} (hw : 0 ≤ w) (hxy : x ≤ y) :
    w * x ≤ w * y := by
  have hdiff : 0 ≤ y - x := by omega
  have hprod : 0 ≤ w * (y - x) := Int.mul_nonneg hw hdiff
  rw [Int.mul_sub] at hprod
  omega

/-- **Theorem 1 (Ideal Value of Directing Is Always Nonnegative):**
    For any finite diagnostic distribution `wt ≥ 0` and finite action set `Fin (A + 1)`:
      `V = ∑_d wt(d) * max_a G(d, a) - max_a ∑_d wt(d) * G(d, a) ≥ 0`. -/
theorem ideal_value_of_directing_nonneg {M A : Nat}
    (wt : Fin M → Int) (hWt : ∀ d, 0 ≤ wt d) (G : Fin M → Fin (A + 1) → Int) :
    0 ≤ valueOfDirecting wt G := by
  unfold valueOfDirecting bestFixedValue idealDirectorValue
  have hBound : ∀ a : Fin (A + 1),
      fixedActionValue wt G a ≤ finSum (fun d => wt d * finMax (G d)) := by
    intro a
    unfold fixedActionValue
    exact finSum_le_finSum _ _ (fun d => mul_le_mul_of_nonneg_left_int (hWt d) (finMax_ge (G d) a))
  have hMaxLe := finMax_le_of_all_le (fixedActionValue wt G) _ hBound
  omega

/-- **Theorem 2 (Exact Collapse When One Fixed Action Dominates — Positive Overhead Strictly Hurts!):**
    If a single fixed action `aStar` is optimal in every diagnostic state (`∀ d a, G d a ≤ G d aStar`),
    then `V = 0` identically — and therefore ANY positive directing/consolidation overhead
    `c_dir > 0` makes the hierarchical director strictly worse than simply running `aStar`! -/
theorem value_of_directing_zero_when_single_action_dominates {M A : Nat}
    (wt : Fin M → Int) (hWt : ∀ d, 0 ≤ wt d)
    (G : Fin M → Fin (A + 1) → Int) (aStar : Fin (A + 1))
    (hDom : ∀ d a, G d a ≤ G d aStar)
    (cDir : Int) (hcDir : 0 < cDir) :
    valueOfDirecting wt G = 0 ∧
    idealDirectorValue wt G - cDir < bestFixedValue wt G := by
  have hMaxEq : ∀ d, finMax (G d) = G d aStar := by
    intro d
    have h1 : finMax (G d) ≤ G d aStar := finMax_le_of_all_le (G d) (G d aStar) (hDom d)
    have h2 : G d aStar ≤ finMax (G d) := finMax_ge (G d) aStar
    omega
  have hIdealEq : idealDirectorValue wt G = fixedActionValue wt G aStar := by
    unfold idealDirectorValue fixedActionValue
    have hfn : (fun d => wt d * finMax (G d)) = (fun d => wt d * G d aStar) := by
      funext d; rw [hMaxEq d]
    rw [hfn]
  have hBestGe : fixedActionValue wt G aStar ≤ bestFixedValue wt G :=
    finMax_ge (fixedActionValue wt G) aStar
  have hNonneg := ideal_value_of_directing_nonneg wt hWt G
  unfold valueOfDirecting at hNonneg ⊢
  omega

/-- **Theorem 3 (Exact Finite-Resource Advantage Threshold for a Learned Director):**
    For ANY learned director `π : Fin M → Fin (A + 1)` with estimation regret `ε = policyRegret wt G π`
    and directing+consolidation overhead `cDir`:
      1. `0 ≤ ε` (estimation regret is always nonnegative),
      2. Exact identity: `(policyValue wt G π - cDir) - bestFixedValue wt G = valueOfDirecting wt G - ε - cDir`,
      3. Strict advantage iff `cDir + ε < V`; strict loss whenever `V < cDir + ε`! -/
theorem learned_director_finite_resource_threshold {M A : Nat}
    (wt : Fin M → Int) (hWt : ∀ d, 0 ≤ wt d)
    (G : Fin M → Fin (A + 1) → Int) (pi : Fin M → Fin (A + 1)) (cDir : Int) :
    let V   := valueOfDirecting wt G
    let eps := policyRegret wt G pi
    let netPi := policyValue wt G pi - cDir
    let netFix := bestFixedValue wt G
    0 ≤ eps ∧
    (netPi - netFix = V - eps - cDir) ∧
    (cDir + eps < V → netFix < netPi) ∧
    (V < cDir + eps → netPi < netFix) := by
  dsimp only
  have hPolLe : policyValue wt G pi ≤ idealDirectorValue wt G := by
    unfold policyValue idealDirectorValue
    exact finSum_le_finSum _ _ (fun d => mul_le_mul_of_nonneg_left_int (hWt d) (finMax_ge (G d) (pi d)))
  unfold valueOfDirecting policyRegret
  refine ⟨by omega, by omega, fun h => by omega, fun h => by omega⟩

/-- **Theorem 4 (Stopping Option Protects Pure-Noise Tasks Against Always-Intervene Loss):**
    If a `stop` action `aStop` has `G d aStop = 0` everywhere, then `0 ≤ idealDirectorValue`,
    whereas on a pure-noise task slice where every active intervention `aAct` has strictly negative
    net value (`G d aAct < 0` on a positive-weight state and `≤ 0` everywhere), always intervening
    yields strictly negative net value (`fixedActionValue wt G aAct < 0`). -/
theorem stop_action_protects_against_noise_loss {M A : Nat}
    (wt : Fin M → Int) (hWt : ∀ d, 0 ≤ wt d)
    (G : Fin M → Fin (A + 1) → Int)
    (aStop aAct : Fin (A + 1))
    (hStop : ∀ d, G d aStop = 0)
    (hNoiseAll : ∀ d, G d aAct ≤ 0)
    (d0 : Fin M) (hWt0 : 0 < wt d0) (hNeg0 : G d0 aAct < 0) :
    0 ≤ idealDirectorValue wt G ∧
    fixedActionValue wt G aAct < 0 := by
  constructor
  · unfold idealDirectorValue
    apply finSum_nonneg
    intro d
    have hGe : 0 ≤ finMax (G d) := by
      have h := finMax_ge (G d) aStop
      rw [hStop d] at h
      exact h
    exact Int.mul_nonneg (hWt d) hGe
  · unfold fixedActionValue
    -- Show -fixedActionValue > 0 by finSum on negated terms
    have hNegLe : ∀ d, wt d * G d aAct ≤ 0 := by
      intro d
      have h1 := mul_le_mul_of_nonneg_left_int (hWt d) (hNoiseAll d)
      simp at h1
      exact h1
    have hNeg0' : wt d0 * G d0 aAct < 0 := by
      have hpos : 0 < wt d0 * (-G d0 aAct) := Int.mul_pos hWt0 (by omega)
      rw [Int.mul_neg] at hpos
      omega
    -- Direct induction showing finSum < 0 if all ≤ 0 and one < 0
    have hAux : ∀ {N : Nat} (f : Fin N → Int), (∀ i, f i ≤ 0) → (∃ i0, f i0 < 0) → finSum f < 0 := by
      intro N f hLe hEx
      induction N with
      | zero => rcases hEx with ⟨i0, _⟩; exact Fin.elim0 i0
      | succ n ih =>
        dsimp [finSum]
        rcases hEx with ⟨i0, hi0⟩
        by_cases hLast : i0 = Fin.last n
        · subst hLast
          have hRest : finSum (fun i => f i.castSucc) ≤ 0 := by
            have := finSum_le_finSum (fun i => f i.castSucc) (fun _ => (0 : Int)) (fun i => hLe i.castSucc)
            have hz : finSum (fun (_ : Fin n) => (0 : Int)) = 0 := finSum_zero _ (fun _ => rfl)
            omega
          omega
        · have hLt : i0.val < n := by
            have h1 := i0.isLt
            have hne : i0.val ≠ n := fun hv => hLast (Fin.ext hv)
            omega
          let i0' : Fin n := ⟨i0.val, hLt⟩
          have hCast : i0'.castSucc = i0 := Fin.ext rfl
          have hSub := ih (fun i => f i.castSucc) (fun i => hLe i.castSucc) ⟨i0', by dsimp; rw [hCast]; exact hi0⟩
          have hLastLe := hLe (Fin.last n)
          omega
    exact hAux (fun d => wt d * G d aAct) hNegLe ⟨d0, hNeg0'⟩


/-! ## Part 2: Impossibility of Fixed X-Only Residual Thresholds (Astra's Hidden-Sign `Z` Counterexample) -/

/-- Joint probability mass (scaled by `×8` to exact `Nat`) over `(X, Z, Y) : Bool × Bool × Bool`. -/
def WorldDist := Bool → Bool → Bool → Nat

/-- **World 1 (`Y = Z`):** `X, Z` are independent fair bits and `Y = Z` deterministically.
    Each of the 4 supported `(X, Z, Z)` triples gets mass `2` (total mass `8`). -/
def world1HiddenZ : WorldDist := fun _x z y =>
  if y == z then 2 else 0

/-- **World 2 (Pure Noise):** `X, Z, Y` are all mutually independent fair bits.
    Every `(X, Z, Y)` triple gets mass `1` (total mass `8`). -/
def world2PureNoise : WorldDist := fun _x _z _y => 1

/-- Marginal distribution on `(X, Y)` summing out the hidden external variable `Z`. -/
def marginalXY (w : WorldDist) (x y : Bool) : Nat :=
  w x false y + w x true y

/-- Matched-decoy probe statistic: `count(Y == Z) - count(Y != Z)` (scaled ×8).
    A matched decoy (`Z'` shuffled independently of `Y`) always has expected agreement `0`. -/
def probeAgreementZ (w : WorldDist) : Int :=
  let agree : Nat :=
    w false false false + w false true true + w true false false + w true true true
  let disagree : Nat :=
    w false false true + w false true false + w true false true + w true true false
  (agree : Int) - (disagree : Int)

/-- **Theorem 5 (Impossibility of Fixed `X`-Only Residual Thresholds):**
    1. World 1 (`Y = Z`, external source `Z` explains 100%) and World 2 (pure noise) have the
       **exact same `(X, Y)` marginal distribution** across every `(x, y) : Bool × Bool`.
    2. Therefore EVERY deterministic critic or residual threshold confined to `(X, Y)` returns
       the **exact same action** in World 1 and World 2 — making it impossible for any `X`-only
       threshold to both probe `Z` in World 1 and stop in World 2! -/
theorem fixed_X_critic_indistinguishable_worlds :
    (∀ x y : Bool, marginalXY world1HiddenZ x y = marginalXY world2PureNoise x y) ∧
    (∀ (xOnlyCritic : (Bool → Bool → Nat) → Bool),
      xOnlyCritic (marginalXY world1HiddenZ) = xOnlyCritic (marginalXY world2PureNoise)) := by
  have hMarg : ∀ x y : Bool, marginalXY world1HiddenZ x y = marginalXY world2PureNoise x y := by
    intro x y
    cases x <;> cases y <;> decide
  refine ⟨hMarg, ?_⟩
  intro xOnlyCritic
  have hFun : marginalXY world1HiddenZ = marginalXY world2PureNoise := by
    funext x y
    exact hMarg x y
  rw [hFun]

/-- **Theorem 6 (Matched-Decoy Probe Strictly Separates Hidden `Z` From Pure Noise):**
    Evaluating external source `Z` against a matched decoy (`0` expected agreement) yields
    exact probe agreement `+8` in World 1 (`Y = Z`) vs. `0` in World 2 (pure noise), strictly
    identifying when the external representation pays off! -/
theorem matched_decoy_probe_separates_hidden_Z_from_noise :
    probeAgreementZ world1HiddenZ = 8 ∧
    probeAgreementZ world2PureNoise = 0 ∧
    probeAgreementZ world2PureNoise < probeAgreementZ world1HiddenZ := by
  refine ⟨by decide, by decide, by decide⟩


/-! ## Part 3: Parent Multi-Objective Pareto Consolidation & Leave-One-Out Pruning -/

/-- **Theorem 7 (Single-Scalar Selection Drops Pareto-Optimal Specialists):**
    Suppose Model 1 has strictly better MAE (`mae1 < mae2`, e.g. `4874 < 4884`) while Model 2
    has strictly fewer catastrophic errors (`cat2 < cat1`, e.g. `108 < 112`).
    Then neither model Pareto-dominates the other: an MAE-only selector discards the safer
    model `m2`, a CatRes-only selector discards the more accurate model `m1`, and keeping the
    Pareto frontier `{m1, m2}` preserves both optima simultaneously! -/
theorem scalar_collapse_drops_pareto_specialist
    (mae1 mae2 cat1 cat2 : Nat)
    (hMae : mae1 < mae2) (hCat : cat2 < cat1) :
    ¬ (mae1 ≤ mae2 ∧ cat1 ≤ cat2) ∧
    ¬ (mae2 ≤ mae1 ∧ cat2 ≤ cat1) ∧
    (min mae1 mae2 = mae1 ∧ min cat1 cat2 = cat2) := by
  omega

/-- **Theorem 8 (Leave-One-Out Ablation Strictly Lowers MDL When a Component Is Deadweight):**
    During Parent Consolidation, if removing component `k` preserves or reduces held-out loss
    (`R_without ≤ R_with`) while strictly lowering model description length (`L_without < L_with`),
    then leave-one-out pruning strictly lowers Two-Part MDL (`R_without + L_without < R_with + L_with`). -/
theorem leave_one_out_pruning_strictly_lowers_mdl
    (R_with R_without L_with L_without : Nat)
    (hLoss : R_without ≤ R_with) (hComp : L_without < L_with) :
    R_without + L_without < R_with + L_with := by
  omega

end HASADirectingTheory

-- Verify zero `sorry` and standard axioms only across all 8 theorems:
#print axioms HASADirectingTheory.ideal_value_of_directing_nonneg
#print axioms HASADirectingTheory.value_of_directing_zero_when_single_action_dominates
#print axioms HASADirectingTheory.learned_director_finite_resource_threshold
#print axioms HASADirectingTheory.stop_action_protects_against_noise_loss
#print axioms HASADirectingTheory.fixed_X_critic_indistinguishable_worlds
#print axioms HASADirectingTheory.matched_decoy_probe_separates_hidden_Z_from_noise
#print axioms HASADirectingTheory.scalar_collapse_drops_pareto_specialist
#print axioms HASADirectingTheory.leave_one_out_pruning_strictly_lowers_mdl
