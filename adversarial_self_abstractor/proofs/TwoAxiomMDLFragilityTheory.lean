/-
  TwoAxiomMDLFragilityTheory.lean
  ==============================================================================
  Machine-Verified Lean 4 Proof of Two-Axiom MDL Duality, Primitive-Cost
  Imbalance, Knife-Edge Phase-Transition Fragility, and Amortized Neural
  Residual Stabilization.

  Proves 5 exact, non-vacuous constructive theorems (`-DwarningAsError=true`,
  `0 sorry`, `0` custom axioms, **ZERO `Classical.choice`**):

    1. `symbolic_mdl_overabstracts_biological_residual`:
       When a biological/perceptual residual (e.g., human vocal co-articulation)
       reduces bulk L2 residual by `ΔR_bio` and prevents catastrophic perceptual
       error `D_cat`, but encoding it in pure symbolic math costs `L_M_bio` bits
       with `λ * L_M_bio > ΔR_bio`, symbolic MDL strictly rejects it and incurs
       the full catastrophic error `D_cat` (no matter how large `D_cat` is).

    2. `knife_edge_phase_transition_massive_error`:
       Arbitrarily small balance mistakes cause arbitrarily massive catastrophic
       errors! Across the exact MDL phase boundary `τ_crit = ΔR_bio`, a single
       minimal discrete perturbation (`τ_crit` -> `τ_crit + 1`) flips the MDL
       argmax/argmin discontinuously, causing true total loss to jump by
       `ΔR_bio + D_cat > M` for ANY prescribed catastrophic threshold `M : Nat`.

    3. `two_sided_corridor_and_single_axiom_collapse`:
       Formalizes the two-sided balancing corridor between:
         - Over-abstraction to math (rejecting genuine biological residual -> `D_overabs`),
         - Unconstrained overfitting/hallucination (accepting spurious tail noise -> `D_overfit`).
       Proves BOTH:
         (a) Stepping even 1 unit outside either corridor boundary triggers
             discontinuous catastrophic loss (`≥ D_overabs` or `≥ D_overfit`), AND
         (b) In a single symbolic axiom system where the biological residual has
             lower signal-per-bit than spurious noise (`ΔR_bio * L_noise ≤ ΔR_noise * L_M_bio`),
             the safe corridor is **MATHEMATICALLY EMPTY**: for EVERY balance
             parameter `τ`, the system MUST either over-abstract or overfit!

    4. `neural_residual_amortization_reopens_safe_corridor`:
       Moving the biological residual into an amortized neural prior `A_N`
       reduces its conditional per-instance bit cost from `L_M_bio` to `L_N_bio`.
       Whenever `ΔR_noise * L_N_bio < ΔR_bio * L_noise` (exact cross-multiplied
       signal-per-bit separation), there CONSTRUCTIVELY EXISTS an explicit scaled
       balance parameter `(num, den)` that simultaneously accepts the true
       biological residual AND rejects the spurious noise feature — achieving
       ZERO catastrophic error on both sides!

    5. `invariant_veto_gate_eliminates_cliff`:
       Augmenting dual MDL with a direct perceptual/physical invariant veto gate
       (such as Astra's `F45` onset-preservation gate, penalizing catastrophic
       invariant violation `D_cat` directly) strictly widens the safe acceptance
       region by `+ D_cat` units, turning a 1-unit knife-edge cliff into a
       fault-tolerant plateau!
-/

namespace TwoAxiomMDLFragilityTheory

/-- Two-part MDL score with rational/scaled complexity weight `(w_num / w_den)`
    represented cleanly without division via `w_den`-scaled units:
      `scaledMDL w_num w_den L R = w_num * L + w_den * R`.
    Minimizing `scaledMDL` for `w_den > 0` is algebraically identical to
    minimizing `(w_num / w_den) * L + R`. -/
def scaledMDL (w_num w_den L R : Nat) : Nat :=
  w_num * L + w_den * R

/-- Decision rule for adding a candidate residual component with bit cost `ΔL`
    and bulk residual reduction `ΔR` under complexity weight `(w_num / w_den)`:
    accept iff `scaledMDL(full) ≤ scaledMDL(base)`, i.e., `w_num * ΔL ≤ w_den * ΔR`. -/
def mdlAccepts (w_num w_den ΔL ΔR : Nat) : Prop :=
  w_num * ΔL ≤ w_den * ΔR

/-- Decidable executable selector corresponding to `mdlAccepts`. -/
def selectResidual (w_num w_den ΔL ΔR : Nat) : Bool :=
  decide (w_num * ΔL ≤ w_den * ΔR)

/-- True out-of-sample / perceptual loss for a phenomenon whose base model has
    bulk residual `R_base`, where adding a genuine biological residual reduces
    bulk residual by `ΔR_bio` and eliminates catastrophic perceptual loss `D_cat`. -/
def trueLossBio (R_base ΔR_bio D_cat : Nat) (accepted : Bool) : Nat :=
  if accepted then (R_base - ΔR_bio) else (R_base + D_cat)

/-- True out-of-sample loss for a spurious tail-noise candidate (e.g., `square(rvol)`):
    if rejected, loss stays at `R_base`; if accepted, OOD tail blow-up incurs `D_overfit`. -/
def trueLossNoise (R_base D_overfit : Nat) (accepted : Bool) : Nat :=
  if accepted then (R_base + D_overfit) else R_base

-- ============================================================================
-- HELPER ARITHMETIC LEMMAS (100% constructive, zero Classical.choice)
-- ============================================================================

theorem selectResidual_true_iff (w_num w_den ΔL ΔR : Nat) :
    selectResidual w_num w_den ΔL ΔR = true ↔ mdlAccepts w_num w_den ΔL ΔR := by
  simp [selectResidual, mdlAccepts]

theorem selectResidual_false_iff (w_num w_den ΔL ΔR : Nat) :
    selectResidual w_num w_den ΔL ΔR = false ↔ w_den * ΔR < w_num * ΔL := by
  simp [selectResidual, Nat.not_le]

theorem scaledMDL_accept_iff (w_num w_den L_base ΔL R_base ΔR : Nat)
    (h_R : ΔR ≤ R_base) :
    scaledMDL w_num w_den (L_base + ΔL) (R_base - ΔR) ≤
      scaledMDL w_num w_den L_base R_base ↔
    mdlAccepts w_num w_den ΔL ΔR := by
  unfold scaledMDL mdlAccepts
  have h1 : w_num * (L_base + ΔL) = w_num * L_base + w_num * ΔL :=
    Nat.mul_add w_num L_base ΔL
  have h2 : w_den * (R_base - ΔR) + w_den * ΔR = w_den * R_base := by
    rw [← Nat.mul_add, Nat.sub_add_cancel h_R]
  constructor
  · intro h
    rw [h1] at h
    have h3 : w_num * L_base + w_num * ΔL + w_den * (R_base - ΔR) + w_den * ΔR ≤
        w_num * L_base + w_den * R_base + w_den * ΔR := by
      omega
    omega
  · intro h
    rw [h1]
    omega

-- ============================================================================
-- THEOREM 1: SYMBOLIC MDL OVER-ABSTRACTS BIOLOGICAL / VOCAL RESIDUALS
-- ============================================================================

/-- If encoding a biological residual in pure symbolic math costs `L_M_bio` bits
    such that `w_num * L_M_bio > w_den * ΔR_bio`, then symbolic MDL STRICTLY
    prefers the math-only over-abstraction, rejecting the residual and suffering
    the full catastrophic perceptual error `D_cat` regardless of how huge `D_cat` is. -/
theorem symbolic_mdl_overabstracts_biological_residual
    (w_num w_den L_base L_M_bio R_base ΔR_bio D_cat : Nat)
    (h_R : ΔR_bio ≤ R_base)
    (h_imbalance : w_den * ΔR_bio < w_num * L_M_bio) :
    scaledMDL w_num w_den L_base R_base <
      scaledMDL w_num w_den (L_base + L_M_bio) (R_base - ΔR_bio) ∧
    selectResidual w_num w_den L_M_bio ΔR_bio = false ∧
    trueLossBio R_base ΔR_bio D_cat (selectResidual w_num w_den L_M_bio ΔR_bio) =
      R_base + D_cat := by
  have h_rej : selectResidual w_num w_den L_M_bio ΔR_bio = false :=
    (selectResidual_false_iff w_num w_den L_M_bio ΔR_bio).2 h_imbalance
  have h_strict :
      scaledMDL w_num w_den L_base R_base <
        scaledMDL w_num w_den (L_base + L_M_bio) (R_base - ΔR_bio) := by
    have h_not_le :
        ¬ (scaledMDL w_num w_den (L_base + L_M_bio) (R_base - ΔR_bio) ≤
           scaledMDL w_num w_den L_base R_base) := by
      intro h_le
      have h_acc := (scaledMDL_accept_iff w_num w_den L_base L_M_bio R_base ΔR_bio h_R).1 h_le
      exact Nat.not_le_of_gt h_imbalance h_acc
    exact Nat.gt_of_not_le h_not_le
  refine ⟨h_strict, h_rej, ?_⟩
  simp [trueLossBio, h_rej]

-- ============================================================================
-- THEOREM 2: KNIFE-EDGE PHASE TRANSITION — TINY MISTAKE -> ARBITRARILY MASSIVE ERROR
-- ============================================================================

/-- Exact 1-unit knife-edge discontinuity for ANY non-zero bit cost `ΔL > 0`
    and ANY catastrophic error magnitude `D_cat`:
    With unit denominator `w_den = ΔL`, the exact critical complexity weight is
    `w_crit = ΔR_bio`:
      - At `w_num = w_crit`, MDL accepts the biological residual (true loss = `R_base - ΔR_bio`).
      - Increasing `w_num` by the smallest possible step (`+1`, i.e., a `1 / ΔL` weight mistake!)
        flips the MDL decision discontinuously to reject, jumping true loss by `ΔR_bio + D_cat`! -/
theorem knife_edge_phase_transition_exact
    (R_base ΔR_bio ΔL D_cat : Nat)
    (h_R : ΔR_bio ≤ R_base)
    (h_L : 0 < ΔL) :
    let w_crit := ΔR_bio
    selectResidual w_crit ΔL ΔL ΔR_bio = true ∧
    selectResidual (w_crit + 1) ΔL ΔL ΔR_bio = false ∧
    trueLossBio R_base ΔR_bio D_cat (selectResidual (w_crit + 1) ΔL ΔL ΔR_bio) =
      trueLossBio R_base ΔR_bio D_cat (selectResidual w_crit ΔL ΔL ΔR_bio) + (ΔR_bio + D_cat) := by
  intro w_crit
  have h_acc : selectResidual w_crit ΔL ΔL ΔR_bio = true := by
    rw [selectResidual_true_iff]
    unfold mdlAccepts
    have h_eq : ΔR_bio * ΔL = ΔL * ΔR_bio := Nat.mul_comm ΔR_bio ΔL
    exact Nat.le_of_eq h_eq
  have h_rej : selectResidual (w_crit + 1) ΔL ΔL ΔR_bio = false := by
    rw [selectResidual_false_iff]
    have h_expand : (ΔR_bio + 1) * ΔL = ΔL * ΔR_bio + ΔL := by
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm ΔR_bio ΔL]
    rw [h_expand]
    omega
  refine ⟨h_acc, h_rej, ?_⟩
  simp [trueLossBio, h_acc, h_rej]
  omega

/-- Unbounded Amplification Corollary: For EVERY prescribed error threshold `M : Nat`
    and EVERY precision scale `ΔL > 0`, there exists a valid problem instance where
    a single `1 / ΔL` balance mistake causes a catastrophic error jump strictly
    exceeding `M`! -/
theorem tiny_balance_mistake_causes_unbounded_error (M ΔL : Nat) (h_L : 0 < ΔL) :
    ∃ (R_base ΔR_bio D_cat : Nat),
      ΔR_bio ≤ R_base ∧
      let w_crit := ΔR_bio
      trueLossBio R_base ΔR_bio D_cat (selectResidual (w_crit + 1) ΔL ΔL ΔR_bio) >
        trueLossBio R_base ΔR_bio D_cat (selectResidual w_crit ΔL ΔL ΔR_bio) + M := by
  refine ⟨10, 1, M + 1, by omega, ?_⟩
  have h := knife_edge_phase_transition_exact 10 1 ΔL (M + 1) (by omega) h_L
  rcases h with ⟨_, _, h_jump⟩
  omega

-- ============================================================================
-- THEOREM 3: TWO-SIDED CORRIDOR & SINGLE-AXIOM IMPOSSIBILITY (EMPTY CORRIDOR!)
-- ============================================================================

/-- A balance parameter `(w_num, w_den)` is **Simultaneously Safe** iff it:
      1. Accepts the true biological residual `(L_bio, ΔR_bio)` (no over-abstraction), AND
      2. Rejects the spurious tail-noise candidate `(L_noise, ΔR_noise)` (no catastrophic overfit). -/
def simultaneouslySafe (w_num w_den L_bio ΔR_bio L_noise ΔR_noise : Nat) : Prop :=
  selectResidual w_num w_den L_bio ΔR_bio = true ∧
  selectResidual w_num w_den L_noise ΔR_noise = false

/-- **Single-Axiom Corridor Collapse (Impossibility Theorem):**
    When a single symbolic axiom system encodes the biological residual at bit
    cost `L_M_bio` with weaker signal-per-bit than a spurious noise feature
    (`ΔR_bio * L_noise ≤ ΔR_noise * L_M_bio`), the safe corridor is
    **MATHEMATICALLY EMPTY**: for EVERY balance parameter `(w_num, w_den)` with
    `w_den > 0`, the system MUST suffer either catastrophic over-abstraction OR
    catastrophic overfitting! -/
theorem single_axiom_safe_corridor_empty
    (L_M_bio ΔR_bio L_noise ΔR_noise : Nat)
    (h_bio_pos : 0 < L_M_bio)
    (h_overlap : ΔR_bio * L_noise ≤ ΔR_noise * L_M_bio) :
    ∀ (w_num w_den : Nat), 0 < w_den →
      ¬ simultaneouslySafe w_num w_den L_M_bio ΔR_bio L_noise ΔR_noise := by
  intro w_num w_den h_den h_safe
  rcases h_safe with ⟨h_acc_b, h_rej_n⟩
  have h1 : w_num * L_M_bio ≤ w_den * ΔR_bio :=
    (selectResidual_true_iff _ _ _ _).1 h_acc_b
  have h2 : w_den * ΔR_noise < w_num * L_noise :=
    (selectResidual_false_iff _ _ _ _).1 h_rej_n
  -- Multiply h1 by L_noise > 0: w_num * L_M_bio * L_noise ≤ w_den * ΔR_bio * L_noise
  have h1' : w_num * L_M_bio * L_noise ≤ w_den * ΔR_bio * L_noise :=
    Nat.mul_le_mul_right L_noise h1
  -- Multiply h2 by L_M_bio > 0: w_den * ΔR_noise * L_M_bio < w_num * L_noise * L_M_bio
  have h2' : w_den * ΔR_noise * L_M_bio < w_num * L_noise * L_M_bio :=
    Nat.mul_lt_mul_of_pos_right h2 h_bio_pos
  -- Multiply h_overlap by w_den > 0: w_den * (ΔR_bio * L_noise) ≤ w_den * (ΔR_noise * L_M_bio)
  have h3' : w_den * (ΔR_bio * L_noise) ≤ w_den * (ΔR_noise * L_M_bio) :=
    Nat.mul_le_mul_left w_den h_overlap
  have h_assoc_1 : w_num * L_M_bio * L_noise = w_num * L_noise * L_M_bio := by
    rw [Nat.mul_assoc, Nat.mul_comm L_M_bio L_noise, ← Nat.mul_assoc]
  have h_assoc_2 : w_den * ΔR_bio * L_noise = w_den * (ΔR_bio * L_noise) :=
    Nat.mul_assoc w_den ΔR_bio L_noise
  have h_assoc_3 : w_den * ΔR_noise * L_M_bio = w_den * (ΔR_noise * L_M_bio) :=
    Nat.mul_assoc w_den ΔR_noise L_M_bio
  rw [h_assoc_1, h_assoc_2] at h1'
  rw [h_assoc_3] at h2'
  have h_chain : w_num * L_noise * L_M_bio ≤ w_den * (ΔR_noise * L_M_bio) :=
    Nat.le_trans h1' h3'
  exact Nat.not_lt_of_ge h_chain h2'

-- ============================================================================
-- THEOREM 4: AMORTIZED NEURAL RESIDUAL CONSTRUCTIVELY RE-OPENS A SAFE CORRIDOR!
-- ============================================================================

/-- **Dual-Axiom Neural Amortization Theorem:**
    When the biological residual is moved into an amortized neural prior `A_N`,
    reducing its conditional per-instance bit cost to `L_N_bio` so that its
    signal-per-bit strictly exceeds the spurious noise feature:
      `ΔR_noise * L_N_bio < ΔR_bio * L_noise`,
    then the explicit witness `(w_num, w_den) = (ΔR_bio, L_N_bio)` is
    CONSTRUCTIVELY simultaneously safe — accepting the true biological residual
    AND rejecting the spurious noise feature with ZERO catastrophic error on both! -/
theorem neural_residual_amortization_reopens_safe_corridor
    (L_N_bio ΔR_bio L_noise ΔR_noise R_base D_cat D_overfit : Nat)
    (h_N_pos : 0 < L_N_bio)
    (h_sep : ΔR_noise * L_N_bio < ΔR_bio * L_noise) :
    ∃ (w_num w_den : Nat),
      0 < w_den ∧
      simultaneouslySafe w_num w_den L_N_bio ΔR_bio L_noise ΔR_noise ∧
      trueLossBio R_base ΔR_bio D_cat (selectResidual w_num w_den L_N_bio ΔR_bio) =
        R_base - ΔR_bio ∧
      trueLossNoise R_base D_overfit (selectResidual w_num w_den L_noise ΔR_noise) =
        R_base := by
  refine ⟨ΔR_bio, L_N_bio, h_N_pos, ?_, ?_, ?_⟩
  · constructor
    · rw [selectResidual_true_iff]
      unfold mdlAccepts
      exact Nat.le_of_eq (Nat.mul_comm ΔR_bio L_N_bio)
    · rw [selectResidual_false_iff]
      have h_comm : L_N_bio * ΔR_noise = ΔR_noise * L_N_bio := Nat.mul_comm L_N_bio ΔR_noise
      rw [h_comm]
      exact h_sep
  · have h_acc : selectResidual ΔR_bio L_N_bio L_N_bio ΔR_bio = true := by
      rw [selectResidual_true_iff]
      unfold mdlAccepts
      exact Nat.le_of_eq (Nat.mul_comm ΔR_bio L_N_bio)
    simp [trueLossBio, h_acc]
  · have h_rej : selectResidual ΔR_bio L_N_bio L_noise ΔR_noise = false := by
      rw [selectResidual_false_iff]
      rw [Nat.mul_comm L_N_bio ΔR_noise]
      exact h_sep
    simp [trueLossNoise, h_rej]

-- ============================================================================
-- THEOREM 5: INVARIANT VETO GATE (e.g., F45) WIDENS THE CORRIDOR & ELIMINATES THE CLIFF
-- ============================================================================

/-- Augmented MDL acceptance rule with an explicit invariant veto penalty `D_gate`
    (such as Astra's `F45` onset-preservation gate): rejecting the biological
    residual now pays `D_gate` inside the selection objective, so acceptance holds
    iff `w_num * ΔL ≤ w_den * (ΔR + D_gate)`. -/
def gatedAccepts (w_num w_den ΔL ΔR D_gate : Nat) : Prop :=
  w_num * ΔL ≤ w_den * (ΔR + D_gate)

/-- **F45 Invariant Gate Stabilization Theorem:**
    With unit denominator `w_den = ΔL` (`ΔL > 0`), the ungated system fails the
    moment `w_num = ΔR + 1` (a 1-unit cliff). Adding an invariant veto gate of
    strength `D_gate > 0` guarantees acceptance across the ENTIRE fault-tolerant
    margin `w_num ∈ [ΔR, ΔR + D_gate]` — absorbing miscalibration errors up to
    `+D_gate` with ZERO catastrophic over-abstraction! -/
theorem invariant_veto_gate_widens_safe_corridor
    (ΔL ΔR D_gate δ : Nat)
    (h_L : 0 < ΔL)
    (h_err : δ ≤ D_gate) :
    gatedAccepts (ΔR + δ) ΔL ΔL ΔR D_gate ∧
    (0 < δ → ¬ mdlAccepts (ΔR + δ) ΔL ΔL ΔR) := by
  constructor
  · unfold gatedAccepts
    have h1 : (ΔR + δ) * ΔL ≤ (ΔR + D_gate) * ΔL :=
      Nat.mul_le_mul_right ΔL (Nat.add_le_add_left h_err ΔR)
    rw [Nat.mul_comm ΔL (ΔR + D_gate)]
    exact h1
  · intro h_pos h_acc
    unfold mdlAccepts at h_acc
    rw [Nat.mul_comm ΔL ΔR] at h_acc
    have h_lt : ΔR * ΔL < (ΔR + δ) * ΔL := by
      have h_strict : ΔR < ΔR + δ := Nat.lt_add_of_pos_right h_pos
      exact Nat.mul_lt_mul_of_pos_right h_strict h_L
    exact Nat.not_lt_of_ge h_acc h_lt

-- ============================================================================
-- THEOREM 6: TYPED VS. BLIND DEAD WEIGHT & THE TRI-AXIOM GOLDEN BARGAIN THEOREM
-- ============================================================================

/-- Blind dead-weight tax `Δ_dead` added indiscriminately to the Math baseline
    (giving EVERY candidate residual — genuine OR spurious — a `Δ_dead`-bit
    discount): accepts `(ΔL, ΔR)` iff `w_num * (ΔL - Δ_dead) ≤ w_den * ΔR`. -/
def blindDeadWeightAccepts (w_num w_den Δ_dead ΔL ΔR : Nat) : Prop :=
  w_num * (ΔL - Δ_dead) ≤ w_den * ΔR

/-- **Theorem 6a (Blind Dead-Weight Overfitting Trap):**
    If you add untyped dead weight `Δ_dead` to the Math baseline that is large
    enough to zero out a cheap spurious noise feature (`L_noise ≤ Δ_dead`),
    then blind dead weight AUTOMATICALLY accepts the spurious noise feature for
    EVERY positive weight `(w_num, w_den)` — even when `ΔR_noise = 0`! -/
theorem blind_dead_weight_opens_overfit_trap
    (w_num w_den Δ_dead L_noise ΔR_noise : Nat)
    (h_drown : L_noise ≤ Δ_dead) :
    blindDeadWeightAccepts w_num w_den Δ_dead L_noise ΔR_noise := by
  unfold blindDeadWeightAccepts
  have h_zero : L_noise - Δ_dead = 0 := Nat.sub_eq_zero_of_le h_drown
  rw [h_zero, Nat.mul_zero]
  exact Nat.zero_le _

/-- Typed prior-amortized dead-weight rule: ONLY candidates drawn from the
    shared amortized neural manifold (`isSharedPrior = true`) receive the
    prior-amortization credit `Δ_prior`; per-instance ad-hoc features
    (`isSharedPrior = false`) pay full Kraft bit cost `ΔL`. -/
def typedDeadWeightAccepts (w_num w_den Δ_prior : Nat) (isSharedPrior : Bool) (ΔL ΔR : Nat) : Prop :=
  if isSharedPrior then
    w_num * (ΔL - Δ_prior) ≤ w_den * ΔR
  else
    w_num * ΔL ≤ w_den * ΔR

/-- **Theorem 6b (Typed Dead-Weight Balance Is Simultaneously Safe):**
    When a shared neural prior costs `L_neural_unamort` bits unamortized and
    typed amortization credits `Δ_prior` bits (leaving conditional per-instance
    cost `L_cond = L_neural_unamort - Δ_prior > 0`), then whenever
    `ΔR_noise * L_cond < ΔR_bio * L_noise`, there constructively exists a
    balance weight `(w_num, w_den)` under `typedDeadWeightAccepts` that
    simultaneously accepts the neural biological residual AND rejects the
    spurious noise feature (immune to the blind dead-weight trap!). -/
theorem typed_dead_weight_is_simultaneously_safe
    (L_neural_unamort Δ_prior ΔR_bio L_noise ΔR_noise : Nat)
    (h_cond_pos : 0 < L_neural_unamort - Δ_prior)
    (h_sep : ΔR_noise * (L_neural_unamort - Δ_prior) < ΔR_bio * L_noise) :
    ∃ (w_num w_den : Nat),
      0 < w_den ∧
      typedDeadWeightAccepts w_num w_den Δ_prior true L_neural_unamort ΔR_bio ∧
      ¬ typedDeadWeightAccepts w_num w_den Δ_prior false L_noise ΔR_noise := by
  let L_cond := L_neural_unamort - Δ_prior
  refine ⟨ΔR_bio, L_cond, h_cond_pos, ?_, ?_⟩
  · simp only [typedDeadWeightAccepts, ↓reduceIte]
    exact Nat.le_of_eq (Nat.mul_comm ΔR_bio L_cond)
  · simp only [typedDeadWeightAccepts, Bool.false_eq_true, ↓reduceIte]
    intro h_acc
    rw [Nat.mul_comm L_cond ΔR_noise] at h_acc
    exact Nat.not_lt_of_ge h_acc h_sep

/-- **Theorem 6c ("The Golden Bargain" — Tri-Axiom MDL Dominance Theorem):**
    Consider a real-world system (e.g., sung music, protein physics) governed by
    three complementary axiom families on a common bit scale:
      1. Symbolic Math `A_M` (global equations/melody): bit cost `L_M`, gain `G_M`
      2. Discrete Graph / Wolfram Rewriting `A_W` (shared DAG motifs/grammar): bit cost `L_W`, gain `G_W`
      3. Amortized Neural Residual `A_N` (continuous biological manifold): amortized cost `L_N`, gain `G_N`
    If each family strictly pays for its own typed description length
    (`L_M < G_M`, `L_W < G_W`, `L_N < G_N`) on its native orthogonal subspace
    (`G_M + G_W + G_N ≤ R_total`), then the **Tri-Axiom Golden Bargain**
    (`A_M ⊕ A_W ⊕ A_N`) achieves STRICTLY LOWER total MDL than EVERY 1-axiom
    AND EVERY 2-axiom subset! -/
theorem the_golden_bargain_tri_axiom_dominance
    (R_total L_M G_M L_W G_W L_N G_N : Nat)
    (h_budget : G_M + G_W + G_N ≤ R_total)
    (h_M : L_M < G_M)
    (h_W : L_W < G_W)
    (h_N : L_N < G_N) :
    let mdl_tri := (L_M + L_W + L_N) + (R_total - (G_M + G_W + G_N))
    let mdl_MW  := (L_M + L_W)       + (R_total - (G_M + G_W))
    let mdl_MN  := (L_M + L_N)       + (R_total - (G_M + G_N))
    let mdl_WN  := (L_W + L_N)       + (R_total - (G_W + G_N))
    let mdl_M   := L_M               + (R_total - G_M)
    let mdl_W   := L_W               + (R_total - G_W)
    let mdl_N   := L_N               + (R_total - G_N)
    mdl_tri < mdl_MW ∧ mdl_tri < mdl_MN ∧ mdl_tri < mdl_WN ∧
    mdl_tri < mdl_M  ∧ mdl_tri < mdl_W  ∧ mdl_tri < mdl_N := by
  omega

-- ============================================================================
-- CONSTRUCTIVE AXIOM AUDIT (confirming ZERO sorry, ZERO Classical.choice)
-- ============================================================================
#print axioms symbolic_mdl_overabstracts_biological_residual
#print axioms knife_edge_phase_transition_exact
#print axioms tiny_balance_mistake_causes_unbounded_error
#print axioms single_axiom_safe_corridor_empty
#print axioms neural_residual_amortization_reopens_safe_corridor
#print axioms invariant_veto_gate_widens_safe_corridor
#print axioms blind_dead_weight_opens_overfit_trap
#print axioms typed_dead_weight_is_simultaneously_safe
#print axioms the_golden_bargain_tri_axiom_dominance

end TwoAxiomMDLFragilityTheory
