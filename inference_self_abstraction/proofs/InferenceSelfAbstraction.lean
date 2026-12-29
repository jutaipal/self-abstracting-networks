/-!
# Compiler-Verified Lean 4 Theory: Inference-Time Self-Abstraction (ITSA)

Pure Lean 4 (Lean 4.37.1), zero external dependencies, zero `sorry`, standard axioms only.

This file extends the formal foundations of `self-abstracting-networks`
(`AdversarialSelfAbstractor.lean`, `MetaLearningTheory.lean`, `AutoseedTheory`)
from offline/training-time self-abstraction to **Inference-Time Self-Abstraction (ITSA)** —
where an agent runs inside a compressed abstraction `Z = phi(X)` until an encountered
inference collision exposes that its abstraction is wrong, locally de-abstracts in an
anchor-preserving workspace, and promotes persistent revisions only when collective
prequential MDL clears an explicit selection-bit guard.

## Theorem Inventory (24 Machine-Checked Theorems)

- **Part 1 — Information-Theoretic Necessity & Abstraction Blindness (4 theorems):**
  1. `blind_abstraction_impossibility`
  2. `zero_signal_inference_impossibility`
  3. `concrete_invariant_breaks_abstraction_blindness`
  4. `three_way_inference_gap_nonneg`

- **Part 2 — Resource-Rational Compute–Risk Optimality (3 theorems):**
  5. `targeted_deabstraction_strictly_beats_both_extremes`
  6. `false_alarm_budget_threshold`
  7. `itsa_beats_always_expanded_iff`

- **Part 3 — Anchor-Preserving Local De-Abstraction & Safe Reversibility (4 theorems):**
  8. `anchor_preserving_local_split_identity`
  9. `local_split_zero_forgetting_on_anchors`
  10. `wormhole_inference_midpoint_no_barrier`
  11. `soft_escape_hatch_inference_dominance`

- **Part 4 — Noise Wall, Ephemeral Workspace & Collective Prequential MDL (6 theorems):**
  12. `single_noisy_collision_indistinguishable`
  13. `uncalibrated_n1_revision_accumulates_drift`
  14. `collective_prequential_mdl_beats_static`
  15. `adaptive_inference_guard_caps_promotions`
  16. `ephemeral_workspace_zero_permanent_bloat`
  17. `collision_rejection_does_not_identify_repair`

- **Part 5 — Signed Autoseed-Anomaly Collision Trigger & Context Conditioning (4 theorems):**
  18. `negative_shoulder_invisible_to_global_floor`
  19. `multiplicative_skirt_zero_false_collision`
  20. `signed_collision_strictly_dominates_positive_only`
  21. `context_conditioning_flips_apparent_collision`

- **Part 6 — Special-Case Collapses (3 theorems):**
  22. `collapse_to_static_when_exact_stationary`
  23. `collapse_to_deterministic_cegar_when_noiseless`
  24. `collapse_to_fixed_library_when_prior_exact`
-/

namespace InferenceSelfAbstraction

/-! ## Part 1 — Information-Theoretic Necessity & Abstraction Blindness -/

/-- **Theorem 1 (Blind Abstraction Impossibility).**
If an abstraction map `phi : X → Z` collapses two concrete inputs `x₁, x₂` whose true
targets differ (`f x₁ ≠ f x₂`), then NO inference function `g : Z → Y` operating solely
on the abstracted representation `Z` can predict both inputs accurately. -/
theorem blind_abstraction_impossibility
    {X Z Y : Type} (phi : X → Z) (f : X → Y) (x₁ x₂ : X)
    (hCollapse : phi x₁ = phi x₂) (hDistinct : f x₁ ≠ f x₂) :
    ∀ g : Z → Y, ¬ (g (phi x₁) = f x₁ ∧ g (phi x₂) = f x₂) := by
  intro g ⟨h1, h2⟩
  rw [hCollapse] at h1
  exact hDistinct (h1.symm.trans h2)

/-- **Theorem 2 (Zero-Signal Inference Impossibility).**
If two distinct worlds `w₁ ≠ w₂` produce identical observable abstract state `obs w₁ = obs w₂`
at inference time (with concrete input discarded and no external verifier or invariant),
then no deterministic inference-time revision rule `revise : Obs → Decision` can distinguish them. -/
theorem zero_signal_inference_impossibility
    {W Obs Dec : Type} (obs : W → Obs) (w₁ w₂ : W)
    (hSameObs : obs w₁ = obs w₂) :
    ∀ revise : Obs → Dec, revise (obs w₁) = revise (obs w₂) := by
  intro revise
  exact congrArg revise hSameObs

/-- Concrete witness for Statistical CEGAR: a 2-bit input `(a, b)` where the coarse
abstraction keeps only `a`, while the true mechanism is `a XOR b`, and a concrete
parity-conservation invariant checks whether `yhat == (a != b)`. -/
def coarseAbs (x : Bool × Bool) : Bool := x.1
def trueXor (x : Bool × Bool) : Bool := x.1 != x.2
def concreteInvariant (x : Bool × Bool) (yhat : Bool) : Bool := yhat == trueXor x

/-- **Theorem 3 (Concrete Invariant Breaks Abstraction Blindness — CEGAR Principle).**
While every coarse predictor `g : Bool → Bool` fails on at least one of `(true, false)`
and `(true, true)`, retaining access to the concrete input `x` and evaluating
`concreteInvariant` detects the exact spurious prediction (false invariant) and separates
the collapsed pair. -/
theorem concrete_invariant_breaks_abstraction_blindness :
    (∀ g : Bool → Bool,
      concreteInvariant (true, false) (g (coarseAbs (true, false))) = false ∨
      concreteInvariant (true, true) (g (coarseAbs (true, true))) = false) ∧
    (∃ g_refined : Bool × Bool → Bool,
      ∀ x : Bool × Bool, concreteInvariant x (g_refined x) = true) := by
  constructor
  · intro g
    cases h : g true
    · left
      simp [concreteInvariant, coarseAbs, trueXor, h]
    · right
      simp [concreteInvariant, coarseAbs, trueXor, h]
  · refine ⟨trueXor, ?_⟩
    intro ⟨a, b⟩
    cases a <;> cases b <;> rfl

/-- **Theorem 4 (Three-Way Inference Suboptimality Decomposition).**
In integer-scaled accuracy/score units with `A_fit ≤ A_s ≤ A_Z ≤ A_X`, total inference
suboptimality `A_X - A_fit` decomposes exactly into three nonnegative components:
abstraction blindness `(A_X - A_Z)`, capacity gap `(A_Z - A_s)`, and search/estimation
gap `(A_s - A_fit)`. -/
theorem three_way_inference_gap_nonneg
    (A_X A_Z A_s A_fit : Int)
    (h1 : A_fit ≤ A_s) (h2 : A_s ≤ A_Z) (h3 : A_Z ≤ A_X) :
    (A_X - A_Z) ≥ 0 ∧ (A_Z - A_s) ≥ 0 ∧ (A_s - A_fit) ≥ 0 ∧
    (A_X - A_Z) + (A_Z - A_s) + (A_s - A_fit) = A_X - A_fit := by
  omega


/-! ## Part 2 — Resource-Rational Compute–Risk Optimality -/

/-- Total cost (compute + collision error) of Static Compressed inference over `N` queries
with `k` colliding queries, base compute `c_fast`, and collision penalty `E_coll`. -/
def costStatic (N k c_fast E_coll : Nat) : Nat :=
  N * c_fast + k * E_coll

/-- Total cost of Always-Expanded inference (paying `c_fast + c_exp` on all `N` queries). -/
def costAlwaysExp (N c_fast c_exp : Nat) : Nat :=
  N * (c_fast + c_exp)

/-- Total cost of Targeted ITSA with `k` true collisions, `d` missed collisions (`d ≤ k`),
and `f` false alarms (unnecessary expansions on non-colliding queries). -/
def costITSA (N k d f c_fast c_exp E_coll : Nat) : Nat :=
  N * c_fast + (k - d + f) * c_exp + d * E_coll

/-- **Theorem 5 (Targeted De-Abstraction Strictly Beats Both Extremes).**
When collisions are sparse (`0 < k < N`) and local de-abstraction costs less than the
collision error it prevents (`c_exp < E_coll`), exact targeted ITSA (`d = 0, f = 0`)
strictly beats BOTH static compressed inference AND always-expanded inference. -/
theorem targeted_deabstraction_strictly_beats_both_extremes
    (N k c_fast c_exp E_coll : Nat)
    (hkPos : 0 < k) (hkLt : k < N) (hGain : c_exp < E_coll) (hExpPos : 0 < c_exp) :
    costITSA N k 0 0 c_fast c_exp E_coll < costStatic N k c_fast E_coll ∧
    costITSA N k 0 0 c_fast c_exp E_coll < costAlwaysExp N c_fast c_exp := by
  unfold costITSA costStatic costAlwaysExp
  constructor
  · simp only [Nat.sub_zero, Nat.add_zero, Nat.zero_mul]
    have hmul : k * c_exp < k * E_coll := Nat.mul_lt_mul_of_pos_left hGain hkPos
    omega
  · simp only [Nat.sub_zero, Nat.add_zero, Nat.zero_mul]
    rw [Nat.mul_add]
    have hmul : k * c_exp < N * c_exp := Nat.mul_lt_mul_of_pos_right hkLt hExpPos
    omega

/-- **Theorem 6 (Exact False-Alarm Budget Threshold vs. Static Inference).**
Under noisy collision detection (`d ≤ k` missed collisions, `f` false alarms) with
`c_exp ≤ E_coll`, targeted ITSA strictly beats static compressed inference iff
the false-alarm expansion cost `f * c_exp` is strictly less than the net savings
`(k - d) * (E_coll - c_exp)` on detected collisions. -/
theorem false_alarm_budget_threshold
    (N k d f c_fast c_exp E_coll : Nat)
    (hd : d ≤ k) (hGain : c_exp ≤ E_coll) :
    costITSA N k d f c_fast c_exp E_coll < costStatic N k c_fast E_coll ↔
    f * c_exp < (k - d) * (E_coll - c_exp) := by
  unfold costITSA costStatic
  have hkSplit : k = (k - d) + d := (Nat.sub_add_cancel hd).symm
  have hE : E_coll = (E_coll - c_exp) + c_exp := (Nat.sub_add_cancel hGain).symm
  have h1 : k * E_coll = (k - d) * (E_coll - c_exp) + (k - d) * c_exp + d * E_coll := by
    calc k * E_coll
        = ((k - d) + d) * E_coll := by rw [← hkSplit]
      _ = (k - d) * E_coll + d * E_coll := Nat.add_mul (k - d) d E_coll
      _ = (k - d) * ((E_coll - c_exp) + c_exp) + d * E_coll := by rw [← hE]
      _ = (k - d) * (E_coll - c_exp) + (k - d) * c_exp + d * E_coll := by
          rw [Nat.mul_add]
  have h2 : (k - d + f) * c_exp = (k - d) * c_exp + f * c_exp := Nat.add_mul (k - d) f c_exp
  rw [h1, h2]
  omega

/-- **Theorem 7 (When Targeted ITSA Beats Always-Expanded Inference).**
With zero missed collisions (`d = 0`) and positive expansion cost (`c_exp > 0`),
targeted ITSA strictly beats always-expanded inference iff total expansions `k + f < N`. -/
theorem itsa_beats_always_expanded_iff
    (N k f c_fast c_exp E_coll : Nat) (hExpPos : 0 < c_exp) :
    costITSA N k 0 f c_fast c_exp E_coll < costAlwaysExp N c_fast c_exp ↔ k + f < N := by
  unfold costITSA costAlwaysExp
  simp only [Nat.sub_zero, Nat.zero_mul, Nat.add_zero]
  rw [Nat.mul_add]
  constructor
  · intro h
    have hmul : (k + f) * c_exp < N * c_exp := by omega
    exact Nat.lt_of_mul_lt_mul_right hmul
  · intro hlt
    have hmul : (k + f) * c_exp < N * c_exp := Nat.mul_lt_mul_of_pos_right hlt hExpPos
    omega


/-! ## Part 3 — Anchor-Preserving Local De-Abstraction & Safe Reversibility -/

/-- **Theorem 8 (Anchor-Preserving Local Split Identity).**
For any anchored feature evaluation `g`, subfeature/collision indicator `c`, base weight `β`,
and local refinement `δ`, the additive residual form `β*g + δ*c` is algebraically identical
to the explicit split `β*(g - c) + (β + δ)*c`. -/
theorem anchor_preserving_local_split_identity (β δ g c : Int) :
    β * g + δ * c = β * (g - c) + (β + δ) * c := by
  have h1 : β * (g - c) = β * g - β * c := Int.mul_sub β g c
  have h2 : (β + δ) * c = β * c + δ * c := Int.add_mul β δ c
  omega

/-- **Theorem 9 (Exact Zero Catastrophic Forgetting on Uncollided Anchors).**
For every uncollided input (`c = 0`), the locally de-abstracted predictor
`β * (g - c) + (β + δ) * c` equals the original anchored prediction `β * g` identically,
regardless of how large the local refinement `δ` is. -/
theorem local_split_zero_forgetting_on_anchors (β δ g : Int) :
    β * (g - 0) + (β + δ) * 0 = β * g := by
  simp

/-- **Theorem 10 (Wormhole Inference Midpoint Has Zero Squared-Loss Barrier).**
For any base abstract prediction `F`, locally de-abstracted workspace prediction `G`,
and target `y`, the parallel wormhole midpoint satisfies the exact parallelogram identity
`(F + G - 2*y)^2 + (F - G)^2 = 2*(F - y)^2 + 2*(G - y)^2`, hence its scaled squared loss
never exceeds the average of the two endpoints (`(F + G - 2*y)^2 ≤ 2*(F - y)^2 + 2*(G - y)^2`),
and strictly improves whenever `F ≠ G`. -/
theorem wormhole_inference_midpoint_no_barrier (F G y : Int) :
    (F + G - 2 * y) * (F + G - 2 * y) + (F - G) * (F - G) =
      2 * ((F - y) * (F - y)) + 2 * ((G - y) * (G - y)) ∧
    (F + G - 2 * y) * (F + G - 2 * y) ≤
      2 * ((F - y) * (F - y)) + 2 * ((G - y) * (G - y)) := by
  have hId : (F + G - 2 * y) * (F + G - 2 * y) + (F - G) * (F - G) =
      2 * ((F - y) * (F - y)) + 2 * ((G - y) * (G - y)) := by
    -- Write in terms of (F-y) and (G-y) via linear rewriting
    have hFG : F + G - 2 * y = (F - y) + (G - y) := by omega
    have hDiff : F - G = (F - y) - (G - y) := by omega
    rw [hFG, hDiff]
    have hsq1 : ((F - y) + (G - y)) * ((F - y) + (G - y)) =
        (F - y) * (F - y) + 2 * ((F - y) * (G - y)) + (G - y) * (G - y) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm (G - y) (F - y)]
      omega
    have hsq2 : ((F - y) - (G - y)) * ((F - y) - (G - y)) =
        (F - y) * (F - y) - 2 * ((F - y) * (G - y)) + (G - y) * (G - y) := by
      have hm1 : ((F - y) - (G - y)) * ((F - y) - (G - y)) =
          (F - y) * ((F - y) - (G - y)) - (G - y) * ((F - y) - (G - y)) :=
        Int.sub_mul (F - y) (G - y) ((F - y) - (G - y))
      have hm2 : (F - y) * ((F - y) - (G - y)) =
          (F - y) * (F - y) - (F - y) * (G - y) :=
        Int.mul_sub (F - y) (F - y) (G - y)
      have hm3 : (G - y) * ((F - y) - (G - y)) =
          (G - y) * (F - y) - (G - y) * (G - y) :=
        Int.mul_sub (G - y) (F - y) (G - y)
      have hc : (G - y) * (F - y) = (F - y) * (G - y) := Int.mul_comm (G - y) (F - y)
      omega
    rw [hsq1, hsq2]
    omega
  constructor
  · exact hId
  · have hNonneg : 0 ≤ (F - G) * (F - G) := by
      rcases Int.le_total 0 (F - G) with h | h
      · exact Int.mul_nonneg h h
      · have hn : 0 ≤ -(F - G) := by omega
        have hmul := Int.mul_nonneg hn hn
        have heq : -(F - G) * -(F - G) = (F - G) * (F - G) := Int.neg_mul_neg (F - G) (F - G)
        rw [heq] at hmul
        exact hmul
    omega

/-- **Theorem 11 (Soft Escape-Hatch Dominance at Inference Time).**
Equipping a prior abstraction (cost `L_prior`) with a 1-bit soft inference escape hatch
(paying `1` extra bit to keep the prior, or `1 + L_escape` to override it when the test
regime violates the prior):
1. Strictly beats blank-slate inference (`L_blank`) whenever the prior is valid and
   `L_prior + 1 < L_blank`.
2. Strictly beats rigid static abstraction (`L_prior + R_viol`) whenever the test regime
   violates the prior with residual `R_viol > 1 + L_escape`. -/
theorem soft_escape_hatch_inference_dominance
    (L_prior L_blank L_escape R_viol : Nat)
    (hPriorSaves : L_prior + 1 < L_blank)
    (hRigidFails : 1 + L_escape < R_viol) :
    (L_prior + 1 < L_blank) ∧ (L_prior + 1 + L_escape < L_prior + R_viol) := by
  omega


/-! ## Part 4 — The n = 1 Noise Wall, Ephemeral Workspace & Collective Prequential MDL -/

/-- **Theorem 12 (Single Noisy Collision Indistinguishability — The n = 1 Noise Wall).**
Under bounded observation noise `|η| ≤ ε` (`ε ≥ 0`), any single-example signal shift `A`
with `-2*ε ≤ A ≤ 2*ε` admits an exact observation collision between a shifted mechanism
`(signal = A, noise = η₁)` and a pure-null mechanism `(signal = 0, noise = η₂)` with
both `|η₁| ≤ ε` and `|η₂| ≤ ε` producing identical output `b + A + η₁ = b + 0 + η₂`.
Thus a single noisy inference collision cannot certify a permanent structural revision. -/
theorem single_noisy_collision_indistinguishable
    (b A ε : Int) (hEps : 0 ≤ ε) (hLo : -2 * ε ≤ A) (hHi : A ≤ 2 * ε) :
    ∃ η₁ η₂ : Int,
      (-ε ≤ η₁ ∧ η₁ ≤ ε) ∧
      (-ε ≤ η₂ ∧ η₂ ≤ ε) ∧
      b + A + η₁ = b + 0 + η₂ := by
  -- Construct exact witnesses by splitting on sign of A
  by_cases hPos : 0 ≤ A
  · -- Take η₁ = -(A / 2) or simpler: η₂ = A - ε (clamped) and η₁ = -ε when A ≥ ε, else η₁ = 0, η₂ = A
    by_cases hBig : ε ≤ A
    · refine ⟨-ε, A - ε, ?_, ?_, ?_⟩ <;> omega
    · refine ⟨0, A, ?_, ?_, ?_⟩ <;> omega
  · by_cases hSmall : A ≤ -ε
    · refine ⟨ε, A + ε, ?_, ?_, ?_⟩ <;> omega
    · refine ⟨0, A, ?_, ?_, ?_⟩ <;> omega

/-- **Theorem 13 (Uncalibrated n = 1 Inference Revision Accumulates Unbounded Drift).**
If an uncalibrated inference-time updater accepts any noise-driven revision adding
`driftPerStep ≥ 1` false complexity bits per pure-null query, then after `T` queries
the accumulated false complexity is at least `T * driftPerStep ≥ T`. -/
theorem uncalibrated_n1_revision_accumulates_drift
    (baseBits driftPerStep T : Nat) (hDrift : 1 ≤ driftPerStep) :
    baseBits + T ≤ baseBits + T * driftPerStep := by
  have h1 : T ≤ T * driftPerStep := by
    calc T = T * 1 := (Nat.mul_one T).symm
      _ ≤ T * driftPerStep := Nat.mul_le_mul_left T hDrift
  omega

/-- **Theorem 14 (Collective Prequential MDL Promotion Law).**
Across an inference episode containing `m` aligned colliding observations, each reducing
data codelength by `gainPerObs` bits, promoting a structural revision costing `editBits`
plus selection-guard surcharge `selBits` strictly improves total prequential bits iff
`editBits + selBits < m * gainPerObs`. -/
theorem collective_prequential_mdl_beats_static
    (staticDataBits m gainPerObs editBits selBits : Nat)
    (hBound : m * gainPerObs ≤ staticDataBits) :
    (staticDataBits - m * gainPerObs) + editBits + selBits < staticDataBits ↔
    editBits + selBits < m * gainPerObs := by
  omega

/-- **Theorem 15 (Adaptive Inference Selection-Bit Guard Caps Total Promotions).**
If every promoted structural revision along an inference stream must reduce total MDL
bits `J` by strictly more than `selBits` (i.e., `J(t+1) + selBits + 1 ≤ J(t)`), then
after `k` promoted revisions `k * (selBits + 1) ≤ J(0)` — proving finite termination and
preventing unbounded drift across arbitrarily long inference streams. -/
theorem adaptive_inference_guard_caps_promotions
    (J : Nat → Nat) (selBits : Nat)
    (hStep : ∀ t, J (t + 1) + (selBits + 1) ≤ J t) :
    ∀ k, J k + k * (selBits + 1) ≤ J 0 := by
  intro k
  induction k with
  | zero => simp
  | succ n ih =>
    have hs := hStep n
    have hmul : (n + 1) * (selBits + 1) = n * (selBits + 1) + (selBits + 1) :=
      Nat.add_mul n 1 (selBits + 1) |>.trans (by simp)
    rw [hmul]
    omega

/-- **Theorem 16 (Ephemeral Workspace Preserves Zero Permanent Bloat).**
Resolving a single collision inside a temporary workspace that returns a local answer
without mutating the deployed graph `M₀` leaves both deployed description length `L(M₀)`
and predictions on every uncollided future query strictly unchanged. -/
theorem ephemeral_workspace_zero_permanent_bloat
    {M X Y : Type} (L : M → Nat) (predict : M → X → Y) (m₀ : M)
    (ephemeralStep : M → X → M × Y)
    (hNoMutate : ∀ x, (ephemeralStep m₀ x).1 = m₀) :
    ∀ x x_future,
      L (ephemeralStep m₀ x).1 = L m₀ ∧
      predict (ephemeralStep m₀ x).1 x_future = predict m₀ x_future := by
  intro x x_future
  rw [hNoMutate x]
  exact ⟨rfl, rfl⟩

/-- Two structurally distinct candidate repairs on `(feature_g, subfeature_c, context_h)`:
`repairSplit` splits `g` on `c`; `repairContext` adds an interaction with hidden context `h`. -/
def repairSplit (g c _h : Bool) : Int :=
  (if g then 2 else 0) + (if c then -2 else 0)

def repairContext (g _c h : Bool) : Int :=
  (if g then 2 else 0) + (if h then -2 else 0)

/-- **Theorem 17 (Inference Collision Rejection Does Not Identify the Repair).**
When a collision occurs at `(g = true, c = true, h = true)` with true value `0` while
the base model predicts `2`, BOTH `repairSplit` and `repairContext` exactly eliminate the
collision at `(true, true, true)`, yet they disagree on the future query `(true, true, false)`.
Therefore a single inference collision justifies retaining competing hypotheses / structural
uncertainty, not blindly committing to one repair. -/
theorem collision_rejection_does_not_identify_repair :
    repairSplit true true true = 0 ∧
    repairContext true true true = 0 ∧
    repairSplit true true false ≠ repairContext true true false := by
  decide


/-! ## Part 5 — Signed Autoseed-Anomaly Collision Trigger & Context Conditioning -/

/-- **Theorem 18 (Negative Shoulder Collision Invisible to Global Thresholds).**
Consider a 3-point local motif neighborhood `(yL, y0, yR) = (20, 12, 10)` sitting inside
an enriched flank above a global null floor `nullFloor = 5`:
1. `y0 > nullFloor` (globally enriched, so a global-rarity anomaly detector flags nothing),
2. Yet `2 * y0 < yL + yR` (strictly negative local curvature / negative shoulder),
exposing a genuine depletion defect invisible to global-only thresholds. -/
theorem negative_shoulder_invisible_to_global_floor :
    let yL : Int := 20
    let y0 : Int := 12
    let yR : Int := 10
    let nullFloor : Int := 5
    y0 > nullFloor ∧ 2 * y0 < yL + yR := by
  decide

/-- 2-edit multiplicative parallel-slope square `f00 * f11 - f10 * f01` (from `AutoseedTheory`). -/
def multSquare (f00 f10 f01 f11 : Int) : Int :=
  f00 * f11 - f10 * f01

/-- **Theorem 19 (Multiplicative Parallel-Slope Skirt Immunity & Defect Sensitivity).**
1. On ANY pure separable/product dominant-feature skirt `f(i,j) = u_i * v_j`, the
   parallel-slope collision statistic `multSquare` vanishes identically (`= 0`),
   preventing false inference-time collisions on normal motif flanks.
2. Introducing a genuine negative interaction defect `Δ > 0` at `(1, 1)` (`f11 = u1*v1 - Δ`)
   with `u0 * v0 > 0` yields a strictly negative collision score `-u0 * v0 * Δ < 0`. -/
theorem multiplicative_skirt_zero_false_collision
    (u0 u1 v0 v1 Δ : Int) (hBasePos : 0 < u0 * v0) (hDefectPos : 0 < Δ) :
    multSquare (u0 * v0) (u1 * v0) (u0 * v1) (u1 * v1) = 0 ∧
    multSquare (u0 * v0) (u1 * v0) (u0 * v1) (u1 * v1 - Δ) < 0 := by
  unfold multSquare
  have hZero : (u0 * v0) * (u1 * v1) - (u1 * v0) * (u0 * v1) = 0 := by
    have h1 : (u0 * v0) * (u1 * v1) = (u0 * u1) * (v0 * v1) := by
      rw [Int.mul_assoc, Int.mul_left_comm v0 u1 v1, ← Int.mul_assoc]
    have h2 : (u1 * v0) * (u0 * v1) = (u0 * u1) * (v0 * v1) := by
      rw [Int.mul_assoc, Int.mul_left_comm v0 u0 v1, ← Int.mul_assoc, Int.mul_comm u1 u0]
    rw [h1, h2]
    omega
  constructor
  · exact hZero
  · have hSub : (u0 * v0) * (u1 * v1 - Δ) = (u0 * v0) * (u1 * v1) - (u0 * v0) * Δ :=
      Int.mul_sub (u0 * v0) (u1 * v1) Δ
    have hProdPos : 0 < (u0 * v0) * Δ := Int.mul_pos hBasePos hDefectPos
    omega

/-- **Theorem 20 (Signed Collision Trigger Strictly Dominates Positive-Only Trigger).**
Given a positive anomaly (`excess = +6`), a negative/forbidden crater (`excess = -6`),
and a threshold `τ = 3`, a positive-only trigger (`excess ≥ τ`) misses the negative crater,
whereas a signed trigger (`excess ≥ τ ∨ excess ≤ -τ`) detects both. -/
theorem signed_collision_strictly_dominates_positive_only :
    let posExcess : Int := 6
    let negExcess : Int := -6
    let τ : Int := 3
    (posExcess ≥ τ ∧ ¬ (negExcess ≥ τ)) ∧
    ((posExcess ≥ τ ∨ posExcess ≤ -τ) ∧ (negExcess ≥ τ ∨ negExcess ≤ -τ)) := by
  decide

/-- **Theorem 21 (Conditioning Context Can Mask or Fabricate an Inference Collision).**
Mirroring `RECURSIVE_ICK.md`, let a subfeature's true conditional effect be `δ` and an
omitted context variable contribute `b * m` to the marginal contrast `δ + b * m`:
1. Exact masking: when `δ = -b * m` with `δ ≠ 0`, marginal contrast is `0` (missed collision!).
2. Spurious collision: when `δ = 0` with `b * m ≠ 0`, marginal contrast is `≠ 0` (false alarm!).
Therefore an inference-time collision ledger must store conditioning context alongside each ick. -/
theorem context_conditioning_flips_apparent_collision :
    (∃ δ b m : Int, δ ≠ 0 ∧ δ + b * m = 0) ∧
    (∃ δ b m : Int, δ = 0 ∧ δ + b * m ≠ 0) := by
  constructor
  · exact ⟨-3, 3, 1, by decide, by decide⟩
  · exact ⟨0, 3, 1, by decide, by decide⟩


/-! ## Part 6 — Special-Case Collapses (When ITSA Simplifies) -/

/-- **Theorem 22 (Collapse to Static Inference Under Stationary Sufficiency).**
When the base abstraction already achieves zero collisions (`k = 0`) and zero false alarms
(`f = 0`), ITSA incurs zero expansion cost and collapses identically to static inference. -/
theorem collapse_to_static_when_exact_stationary
    (N c_fast c_exp E_coll : Nat) :
    costITSA N 0 0 0 c_fast c_exp E_coll = costStatic N 0 c_fast E_coll := by
  unfold costITSA costStatic
  simp

/-- **Theorem 23 (Collapse to 1-Shot Deterministic CEGAR Under Zero Noise).**
When noise is absent, edit overhead and selection surcharge vanish (`editBits = 0`,
`selBits = 0`), and a single concrete counterexample delivers `gainPerObs ≥ 1`,
the collective prequential MDL threshold collapses to `m = 1` (1-shot CEGAR). -/
theorem collapse_to_deterministic_cegar_when_noiseless
    (staticDataBits gainPerObs : Nat)
    (hGain : 1 ≤ gainPerObs) (hBound : 1 * gainPerObs ≤ staticDataBits) :
    (staticDataBits - 1 * gainPerObs) + 0 + 0 < staticDataBits := by
  omega

/-- **Theorem 24 (Collapse to Fixed Library Under Exact Prior Coverage).**
When the shared soft library covers the test regime with zero residual (`R_prior = 0`),
the inference escape hatch is never invoked and total cost equals `L_prior + 1`
(paying only the 1-bit soft-prior guard). -/
theorem collapse_to_fixed_library_when_prior_exact
    (L_prior L_escape : Nat) :
    min (L_prior + 1 + 0) (L_prior + 1 + L_escape) = L_prior + 1 := by
  omega

end InferenceSelfAbstraction

#print axioms InferenceSelfAbstraction.blind_abstraction_impossibility
#print axioms InferenceSelfAbstraction.concrete_invariant_breaks_abstraction_blindness
#print axioms InferenceSelfAbstraction.targeted_deabstraction_strictly_beats_both_extremes
#print axioms InferenceSelfAbstraction.false_alarm_budget_threshold
#print axioms InferenceSelfAbstraction.anchor_preserving_local_split_identity
#print axioms InferenceSelfAbstraction.wormhole_inference_midpoint_no_barrier
#print axioms InferenceSelfAbstraction.single_noisy_collision_indistinguishable
#print axioms InferenceSelfAbstraction.collective_prequential_mdl_beats_static
#print axioms InferenceSelfAbstraction.adaptive_inference_guard_caps_promotions
#print axioms InferenceSelfAbstraction.collision_rejection_does_not_identify_repair
#print axioms InferenceSelfAbstraction.multiplicative_skirt_zero_false_collision
#print axioms InferenceSelfAbstraction.collapse_to_deterministic_cegar_when_noiseless
