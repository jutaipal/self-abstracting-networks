/-!
# Dissimilar-Redundancy Safety Harness & Flight-Control Voter Theory
## Constructive Zero-Choice Lean 4.16.0 Formalization (Zero Mathlib, Zero `sorry`)
-/

namespace DissimilarSafetyHarnessTheory

/-- Exact integer absolute value `|a| : Nat`. -/
def iabs (a : Int) : Nat := a.natAbs

/-- Dissimilar safety voter: pass `y_ai` iff it agrees with `y_sana` within `τ`, else steer to `y_sana`. -/
def dissimilarVoter (y_ai y_sana : Int) (τ : Nat) : Int :=
  if iabs (y_ai - y_sana) ≤ τ then y_ai else y_sana

/-- Clamp any output into a verified physical safety interval `[lo, hi]`. -/
def clipInterval (lo hi y : Int) : Int :=
  if y < lo then lo else if hi < y then hi else y

/-- 3-channel dissimilar median voter. -/
def median3 (a b c : Int) : Int :=
  if a ≤ b then
    if b ≤ c then b else if a ≤ c then c else a
  else
    if a ≤ c then a else if b ≤ c then c else b

private theorem iabs_sub_triangle (a b c : Int) :
    iabs (a - c) ≤ iabs (a - b) + iabs (b - c) := by
  unfold iabs
  omega

private theorem iabs_sub_comm (a b : Int) : iabs (a - b) = iabs (b - a) := by
  unfold iabs
  omega

/-- Theorem 1 (Common-Mode Failure of Identical Clones):
    If `k` redundant channels all run the SAME model `f`, every channel suffers
    the exact same catastrophic error `> C` on any failure input `x`. -/
theorem identical_clones_common_mode_failure
    (f : Int → Int) (y_true x : Int) (C : Nat)
    (hcat : C < iabs (f x - y_true)) :
    ∀ _channel : Nat, C < iabs (f x - y_true) :=
  fun _ => hcat

/-- Theorem 2 (Dissimilar Voter Strict Universal Error Bound):
    If the dissimilar symbolic monitor satisfies `|y_sana - y_true| ≤ δ`, then
    for EVERY possible black-box AI output `y_ai : Int`,
    `|dissimilarVoter y_ai y_sana τ - y_true| ≤ τ + δ`. -/
theorem dissimilar_voter_strict_error_bound
    (y_ai y_sana y_true : Int) (δ τ : Nat)
    (hsana : iabs (y_sana - y_true) ≤ δ) :
    iabs (dissimilarVoter y_ai y_sana τ - y_true) ≤ τ + δ := by
  unfold dissimilarVoter
  split
  · have htri := iabs_sub_triangle y_ai y_sana y_true
    omega
  · omega

/-- Theorem 3 (Zero Catastrophic Failures Guarantee):
    Whenever `τ + δ < C`, NO black-box hallucination `y_ai` can cause error `≥ C`! -/
theorem dissimilar_voter_zero_catastrophic_failures
    (y_ai y_sana y_true : Int) (δ τ C : Nat)
    (hsana : iabs (y_sana - y_true) ≤ δ)
    (hmargin : τ + δ < C) :
    iabs (dissimilarVoter y_ai y_sana τ - y_true) < C := by
  have hb := dissimilar_voter_strict_error_bound y_ai y_sana y_true δ τ hsana
  omega

/-- Theorem 4 (In-Domain Zero-Degradation Pass-Through):
    Whenever `|y_ai - y_true| ≤ ε` and `ε + δ ≤ τ`, the voter passes `y_ai` untouched. -/
theorem dissimilar_voter_in_domain_passthrough
    (y_ai y_sana y_true : Int) (ε δ τ : Nat)
    (hai : iabs (y_ai - y_true) ≤ ε)
    (hsana : iabs (y_sana - y_true) ≤ δ)
    (htol : ε + δ ≤ τ) :
    dissimilarVoter y_ai y_sana τ = y_ai := by
  unfold dissimilarVoter
  have htri : iabs (y_ai - y_sana) ≤ iabs (y_ai - y_true) + iabs (y_true - y_sana) :=
    iabs_sub_triangle y_ai y_true y_sana
  rw [iabs_sub_comm y_true y_sana] at htri
  have hle : iabs (y_ai - y_sana) ≤ τ := by omega
  simp [hle]

/-- Theorem 5 (Safety-Envelope Projection Never Increases Error):
    If `lo ≤ y_true ≤ hi`, clamping ANY prediction into `[lo, hi]` obeys `[lo, hi]`
    AND never increases `|y - y_true|`. -/
theorem clip_interval_nonexpansive
    (lo hi y y_true : Int) (hlo : lo ≤ y_true) (hhi : y_true ≤ hi) :
    lo ≤ clipInterval lo hi y ∧
    clipInterval lo hi y ≤ hi ∧
    iabs (clipInterval lo hi y - y_true) ≤ iabs (y - y_true) := by
  unfold clipInterval iabs
  if h1 : y < lo then
    simp only [h1, ite_true]
    refine ⟨by omega, by omega, by omega⟩
  else
    simp only [h1, ite_false]
    if h2 : hi < y then
      simp only [h2, ite_true]
      refine ⟨by omega, by omega, by omega⟩
    else
      simp only [h2, ite_false]
      refine ⟨by omega, by omega, by omega⟩

/-- Theorem 6 (Exact 3-Channel Dissimilar Majority Recovery):
    If 2 of 3 dissimilar channels agree on `y_true`, a single arbitrary Byzantine
    channel `y_bad` is 100% outvoted. -/
theorem dissimilar_median3_byzantine_immunity (y_true y_bad : Int) :
    median3 y_true y_true y_bad = y_true ∧
    median3 y_true y_bad y_true = y_true ∧
    median3 y_bad y_true y_true = y_true := by
  unfold median3
  if h1 : y_true ≤ y_bad then
    if h2 : y_bad ≤ y_true then
      have heq : y_bad = y_true := by omega
      subst heq; simp
    else
      simp [h1, h2]
  else
    have h2 : y_bad ≤ y_true := by omega
    simp [h1, h2]

#print axioms identical_clones_common_mode_failure
#print axioms dissimilar_voter_strict_error_bound
#print axioms dissimilar_voter_zero_catastrophic_failures
#print axioms dissimilar_voter_in_domain_passthrough
#print axioms clip_interval_nonexpansive
#print axioms dissimilar_median3_byzantine_immunity

end DissimilarSafetyHarnessTheory
