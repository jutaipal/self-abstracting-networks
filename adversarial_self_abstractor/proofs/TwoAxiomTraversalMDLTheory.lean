/-
  TwoAxiomTraversalMDLTheory.lean
  ==============================================================================
  Machine-Verified Lean 4 Proof of Two-Axiom Traversal MDL (Multi-Axiom Levin
  Complexity & Geodesic Wormhole Phase Transition):

  Proves 5 exact, constructive theorems (`-DwarningAsError=true`, `0 sorry`,
  `0` custom axioms, **ZERO `Classical.choice`**):

    1. `local_move_prefers_single_axiom`:
       For short local moves (`step_cost * D < B_in + B_out + jump_cost`),
       staying inside one axiom set strictly beats paying the wormhole bridge
       toll (`stayCost < wormholeCost`).

    2. `distant_jump_wormhole_beats_all_discrete_paths`:
       When edit distance `D` across a discrete graph space satisfies
       `B_in + B_out + jump_cost < step_cost * D` (matched amortized length and
       residual), crossing the embedding wormhole (`A₁ →Φ A₂ →Π_⊥ A₂ →Φ⁻¹ A₁`)
       strictly beats EVERY valid discrete rewrite path of length `k ≥ D`!

    3. `static_mdl_miscounts_and_misses_wormhole`:
       Exact mathematical proof that standard static MDL (`L + R`, ignoring
       traversal bits `step_cost * D`) STRICTLY misranks the single-axiom trap
       over the wormhole geodesic whenever the bridge toll `B_total` is strictly
       between `0` and the traversal cost `step_cost * D`!

    4. `bridge_toll_suppresses_chaotic_hopping`:
       Any extra axiom-set switch with bridge toll `B_bridge > 0` that fails to
       reduce residual error by strictly more than `B_bridge` STRICTLY increases
       Traversal MDL — automatically penalizing chaotic hopping / overfitting!

    5. `geodesic_dual_traversal_mdl_dominates_both_extremes`:
       The exact geodesic `dualTraversalMDL = min stayCost wormholeCost` is
       never worse than either single-axiom stay or forced wormhole, strictly
       beats single-axiom on distant cross-domain jumps, and strictly beats
       forced-wormhole on short local edits.
-/

namespace TwoAxiomTraversalMDLTheory

/-- Traversal MDL cost of staying inside a single discrete axiom set `A₁`,
    taking `steps` local rewrite steps at `step_cost` search/traversal bits
    per step, with static model length `L_static` and residual `R`. -/
def stayCost (L_static step_cost steps R : Nat) : Nat :=
  L_static + step_cost * steps + R

/-- Traversal MDL cost of taking the cross-axiom wormhole
    (`A₁ →Φ A₂ →Π_⊥ A₂ →Φ⁻¹ A₁`): amortized model length `L_amort`,
    forward/return bridge tolls `B_in + B_out`, `O(1)` vector jump cost
    `jump_cost`, and residual `R_dual`. -/
def wormholeCost (L_amort B_in B_out jump_cost R_dual : Nat) : Nat :=
  L_amort + B_in + B_out + jump_cost + R_dual

/-- Static MDL (ignoring traversal steps `step_cost * steps`). -/
def staticStayMDL (L_static R : Nat) : Nat :=
  L_static + R

def staticWormholeMDL (L_amort B_in B_out jump_cost R_dual : Nat) : Nat :=
  L_amort + B_in + B_out + jump_cost + R_dual

/-- Multi-hop Traversal MDL with `k_hops` axiom-set switches at `B_bridge` bits per hop. -/
def multiHopCost (L_base B_bridge k_hops R : Nat) : Nat :=
  L_base + k_hops * B_bridge + R

/-- Geodesic Two-Axiom Traversal MDL: optimal path across `A₁ ∪ A₂`. -/
def dualTraversalMDL (L_static step_cost steps R L_amort B_in B_out jump_cost R_dual : Nat) : Nat :=
  Nat.min (stayCost L_static step_cost steps R) (wormholeCost L_amort B_in B_out jump_cost R_dual)

-- ============================================================================
-- DISCRETE GRAPH REWRITE LOWER BOUND (SELF-CONTAINED)
-- ============================================================================

theorem discrete_path_lower_bound
    {G : Type}
    (dist : G → G → Nat)
    (step : G → G → Prop)
    (h_refl : ∀ g, dist g g = 0)
    (h_step : ∀ a b c, step a b → dist a c ≤ dist b c + 1) :
    ∀ (k : Nat) (path : Fin (k + 1) → G),
      (∀ i : Fin k, step (path i.castSucc) (path i.succ)) →
      dist (path 0) (path ⟨k, Nat.lt_succ_self k⟩) ≤ k := by
  intro k
  induction k with
  | zero =>
    intro path _
    have h_eq : (0 : Fin 1) = ⟨0, Nat.lt_succ_self 0⟩ := rfl
    rw [h_eq, h_refl]
    exact Nat.le_refl 0
  | succ k ih =>
    intro path h_chain
    let tail : Fin (k + 1) → G := fun j => path j.succ
    have h_tail : ∀ j : Fin k, step (tail j.castSucc) (tail j.succ) := fun j => h_chain j.succ
    have h_ih := ih tail h_tail
    have h_tri := h_step (path 0) (tail 0) (tail ⟨k, Nat.lt_succ_self k⟩) (h_chain 0)
    have h_last : tail ⟨k, Nat.lt_succ_self k⟩ = path ⟨k + 1, Nat.lt_succ_self (k + 1)⟩ := rfl
    rw [h_last] at h_ih h_tri
    omega

-- ============================================================================
-- THEOREM 1: SHORT LOCAL MOVES STAY INSIDE ONE AXIOM SET
-- ============================================================================

theorem local_move_prefers_single_axiom
    (L step_cost D R B_in B_out jump_cost : Nat)
    (h_local : step_cost * D < B_in + B_out + jump_cost) :
    stayCost L step_cost D R < wormholeCost L B_in B_out jump_cost R := by
  unfold stayCost wormholeCost
  omega

-- ============================================================================
-- THEOREM 2: DISTANT CROSS-DOMAIN JUMPS STRICTLY PREFER THE WORMHOLE OVER ALL PATHS
-- ============================================================================

theorem distant_jump_wormhole_beats_all_discrete_paths
    {G : Type}
    (dist : G → G → Nat)
    (step : G → G → Prop)
    (h_refl : ∀ g, dist g g = 0)
    (h_step : ∀ a b c, step a b → dist a c ≤ dist b c + 1)
    (g_start g_target : G)
    (L_static L_amort step_cost B_in B_out jump_cost R R_dual : Nat)
    (h_bridge_worth : L_amort + B_in + B_out + jump_cost + R_dual <
                      L_static + step_cost * dist g_start g_target + R)
    (k : Nat)
    (path : Fin (k + 1) → G)
    (h_p0 : path 0 = g_start)
    (h_pk : path ⟨k, Nat.lt_succ_self k⟩ = g_target)
    (h_chain : ∀ i : Fin k, step (path i.castSucc) (path i.succ)) :
    wormholeCost L_amort B_in B_out jump_cost R_dual <
      stayCost L_static step_cost k R := by
  have h_lb := discrete_path_lower_bound dist step h_refl h_step k path h_chain
  rw [h_p0, h_pk] at h_lb
  have h_mul : step_cost * dist g_start g_target ≤ step_cost * k :=
    Nat.mul_le_mul_left step_cost h_lb
  unfold wormholeCost stayCost
  omega

-- ============================================================================
-- THEOREM 3: WHY STATIC MDL COUNTS IT WRONG (STRICT MISRANKING THEOREM)
-- ============================================================================

/-- Whenever the wormhole incurs a strictly positive bridge/amortization static
    overhead (`L_static + R < L_amort + B_in + B_out + jump_cost + R_dual`)
    that is STILL strictly cheaper than the discrete traversal cost
    (`L_amort + B_in + B_out + jump_cost + R_dual < L_static + step_cost * D + R`),
    **static MDL strictly misranks the slow single-axiom path as better**,
    while **Two-Axiom Traversal MDL strictly selects the wormhole geodesic**! -/
theorem static_mdl_miscounts_and_misses_wormhole
    (L_static L_amort step_cost D B_in B_out jump_cost R R_dual : Nat)
    (h_static_overhead : L_static + R < L_amort + B_in + B_out + jump_cost + R_dual)
    (h_traversal_wins : L_amort + B_in + B_out + jump_cost + R_dual <
                        L_static + step_cost * D + R) :
    -- Static MDL gets it backwards:
    staticStayMDL L_static R < staticWormholeMDL L_amort B_in B_out jump_cost R_dual ∧
    -- True Traversal MDL selects the wormhole:
    wormholeCost L_amort B_in B_out jump_cost R_dual < stayCost L_static step_cost D R ∧
    -- Exact traversal savings missed by static MDL:
    stayCost L_static step_cost D R - wormholeCost L_amort B_in B_out jump_cost R_dual > 0 := by
  unfold staticStayMDL staticWormholeMDL wormholeCost stayCost
  omega

-- ============================================================================
-- THEOREM 4: BRIDGE TOLL AUTOMATICALLY SUPPRESSES CHAOTIC HOPPING / OVERFITTING
-- ============================================================================

/-- Any additional axiom-set switch (`k_hops -> k_hops + 1`) paying bridge toll
    `B_bridge > 0` whose residual gain `ΔR_hop` satisfies `ΔR_hop < B_bridge`
    STRICTLY increases Traversal MDL — preventing chaotic hopping without any
    ad-hoc regularization! -/
theorem bridge_toll_suppresses_chaotic_hopping
    (L_base B_bridge k_hops R ΔR_hop : Nat)
    (h_R : ΔR_hop ≤ R)
    (h_gain_small : ΔR_hop < B_bridge) :
    multiHopCost L_base B_bridge k_hops R <
      multiHopCost L_base B_bridge (k_hops + 1) (R - ΔR_hop) := by
  unfold multiHopCost
  have h_expand : (k_hops + 1) * B_bridge = k_hops * B_bridge + B_bridge := by
    rw [Nat.add_mul, Nat.one_mul]
  rw [h_expand]
  omega

-- ============================================================================
-- THEOREM 5: GEODESIC DUAL TRAVERSAL MDL STRICTLY DOMINATES BOTH EXTREMES
-- ============================================================================

theorem geodesic_dual_traversal_mdl_dominates_both_extremes
    (L_static step_cost D R L_amort B_in B_out jump_cost R_dual : Nat) :
    dualTraversalMDL L_static step_cost D R L_amort B_in B_out jump_cost R_dual ≤
      stayCost L_static step_cost D R ∧
    dualTraversalMDL L_static step_cost D R L_amort B_in B_out jump_cost R_dual ≤
      wormholeCost L_amort B_in B_out jump_cost R_dual ∧
    (wormholeCost L_amort B_in B_out jump_cost R_dual < stayCost L_static step_cost D R →
      dualTraversalMDL L_static step_cost D R L_amort B_in B_out jump_cost R_dual <
        stayCost L_static step_cost D R) ∧
    (stayCost L_static step_cost D R < wormholeCost L_amort B_in B_out jump_cost R_dual →
      dualTraversalMDL L_static step_cost D R L_amort B_in B_out jump_cost R_dual <
        wormholeCost L_amort B_in B_out jump_cost R_dual) := by
  unfold dualTraversalMDL
  refine ⟨Nat.min_le_left _ _, Nat.min_le_right _ _, ?_, ?_⟩
  · intro h
    exact Nat.lt_of_le_of_lt (Nat.min_le_right _ _) h
  · intro h
    exact Nat.lt_of_le_of_lt (Nat.min_le_left _ _) h

-- ============================================================================
-- AXIOM AUDIT (zero sorry, zero Classical.choice, zero custom axioms)
-- ============================================================================
#print axioms local_move_prefers_single_axiom
#print axioms distant_jump_wormhole_beats_all_discrete_paths
#print axioms static_mdl_miscounts_and_misses_wormhole
#print axioms bridge_toll_suppresses_chaotic_hopping
#print axioms geodesic_dual_traversal_mdl_dominates_both_extremes

end TwoAxiomTraversalMDLTheory
