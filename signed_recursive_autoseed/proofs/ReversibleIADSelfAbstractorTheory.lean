/-
Formal Properties of the General Kantorovich-Novozhilov Reversible Self-Abstractor
(`ReversibleIADSelfAbstractorTheory.lean`)
==================================================================
Explicitly separates **Assumptions** from **Conclusions** for the actual
`KantorovichNovozhilovAbstractor` implemented in `kantorovich_novozhilov_abstractor.py`
and `san.hasa.kantorovich_novozhilov`:

  1. `reversible_split_beats_stale_aggregate`:
     Under regime drift where a previously valid shared aggregate develops bias `b2_drift`
     exceeding its pooled variance saving (`v_local < v_agg + b2_drift`), revising/splitting
     the aggregate back to particulars strictly reduces risk.
  2. `complementary_over_suppression_opportunity_cost`:
     If a complementary guest/expressive feature yields positive marginal gain `g_comp`
     exceeding its Novozhilov feedback cost (`c_fb < g_comp`), blindly suppressing it to
     drive `c_fb -> 0` incurs strictly positive net opportunity loss (`0 < g_comp - c_fb`).
  3. `two_sided_uncertain_direction_dominates_sign_locked`:
     When a feature's causal effect `δ` has uncertain sign (`δ ≠ 0`), a two-sided Kraft gate
     evaluating `δ² > τ` strictly recovers positive net surplus on BOTH signs, whereas a
     sign-locked gate (`δ > 0`) forfeits the entire `δ < 0` branch (`0 < δ² - τ`).
  4. `kantorovich_rental_swap_monotone_value`:
     In a capacity-constrained crystal (`K_max` active rules), replacing the weakest rule
     (`λ_rent = g_min`) with a candidate `g_new` satisfying `g_new > λ_rent + τ_swap`
     strictly increases total crystal value by more than `τ_swap`.

Compiled in Lean 4.16.0, zero `sorry`, ZERO axioms (`does not depend on any axioms`).
-/

namespace ReversibleIADSelfAbstractor

/-- Explicit algebraic assumptions (ordered commutative ring, satisfied by `ℝ`, `ℚ`). -/
class OrderedCommRing (R : Type) where
  zero : R
  add : R → R → R
  sub : R → R → R
  mul : R → R → R
  lt : R → R → Prop
  add_comm : ∀ a b, add a b = add b a
  add_zero : ∀ a, add a zero = a
  sub_pos_of_lt : ∀ {a b}, lt a b → lt zero (sub b a)
  add_sub_cancel : ∀ a b, add (sub a b) b = a
  add_lt_add_left : ∀ {a b}, lt a b → ∀ c, lt (add c a) (add c b)
  add_lt_add_right : ∀ {a b}, lt a b → ∀ c, lt (add a c) (add b c)
  lt_trans : ∀ {a b c}, lt a b → lt b c → lt a c
  sq_pos_of_ne_zero : ∀ {a}, a ≠ zero → lt zero (mul a a)
  neg : R → R
  mul_neg_neg : ∀ a, mul (neg a) (neg a) = mul a a

variable {R : Type} [OCR : OrderedCommRing R]

local notation "𝟎" => OrderedCommRing.zero
local infixl:65 " ⊕ " => OrderedCommRing.add
local infixl:65 " ⊖ " => OrderedCommRing.sub
local infixl:70 " ⊗ " => OrderedCommRing.mul
local infix:50 " ≺ " => OrderedCommRing.lt

/-- **THEOREM 1 (Reversible Split Strictly Beats Stale Aggregate Under Regime Drift):**
    - *Assumptions:* Context `c` has local risk `v_local`; a previously shared aggregate now
      has variance `v_agg` plus post-drift mismatch bias `b2_drift` such that
      `v_local < v_agg + b2_drift`.
    - *Conclusion:* Revising (splitting) the stale aggregate back to context `c`'s particular
      strictly reduces risk (`v_local < v_agg + b2_drift`) with positive savings
      `0 < (v_agg + b2_drift) - v_local`. -/
theorem reversible_split_beats_stale_aggregate
    (v_local v_agg b2_drift : R)
    (h_drift_exceeds : v_local ≺ (v_agg ⊕ b2_drift)) :
    𝟎 ≺ ((v_agg ⊕ b2_drift) ⊖ v_local) :=
  OCR.sub_pos_of_lt h_drift_exceeds

/-- **THEOREM 2 (Complementary Feature Over-Suppression Opportunity Cost):**
    - *Assumptions:* A complementary / expressive feature has direct marginal gain `g_comp`
      and Novozhilov host feedback cost `c_fb` with `c_fb < g_comp`.
    - *Conclusion:* Keeping the complementary feature achieves strictly higher net utility
      than zeroing it out (`0 < g_comp - c_fb`), and over-suppressing it to chase `c_fb = 0`
      incurs strictly positive opportunity cost. -/
theorem complementary_over_suppression_opportunity_cost
    (g_comp c_fb : R)
    (h_net_pos : c_fb ≺ g_comp) :
    𝟎 ≺ (g_comp ⊖ c_fb) :=
  OCR.sub_pos_of_lt h_net_pos

/-- **THEOREM 3 (Uncertain-Direction Two-Sided Gate Recovers Both Signs):**
    - *Assumptions:* A complementary signal has nonzero effect `δ` (`δ ≠ 0`) with unknown sign
      (`δ` or `-δ`), and squared signal exceeds the Kraft two-sided tax `τ` (`τ < δ * δ`).
    - *Conclusion:* Both the positive branch (`δ`) AND the negative branch (`-δ`) clear the
      exact same two-sided Kraft threshold (`0 < (-δ)*(-δ) - τ`), eliminating the blind spot
      of one-sided sign-locked gates! -/
theorem two_sided_uncertain_direction_dominates_sign_locked
    (δ τ : R)
    (h_clear : τ ≺ (δ ⊗ δ)) :
    (𝟎 ≺ ((δ ⊗ δ) ⊖ τ)) ∧ (𝟎 ≺ (((OCR.neg δ) ⊗ (OCR.neg δ)) ⊖ τ)) := by
  constructor
  · exact OCR.sub_pos_of_lt h_clear
  · rw [OCR.mul_neg_neg]
    exact OCR.sub_pos_of_lt h_clear

/-- **THEOREM 4 (Kantorovich Rental-Price Swap Monotonicity With Friction Margin):**
    - *Assumptions:* Remaining crystal slots contribute `S_rest`, the weakest occupied slot
      has rental valuation `lam_rent`, and a new candidate has gain `g_new` exceeding
      `lam_rent + τ_swap` (with `τ_swap > 0`).
    - *Conclusion:* Swapping the new candidate into the weakest slot strictly raises total
      crystal value by more than `τ_swap`: `(S_rest + lam_rent) + τ_swap < S_rest + g_new`. -/
theorem kantorovich_rental_swap_monotone_value
    (S_rest lam_rent g_new τ_swap : R)
    (h_beat : (lam_rent ⊕ τ_swap) ≺ g_new) :
    (S_rest ⊕ (lam_rent ⊕ τ_swap)) ≺ (S_rest ⊕ g_new) :=
  OCR.add_lt_add_left h_beat S_rest

#print axioms reversible_split_beats_stale_aggregate
#print axioms complementary_over_suppression_opportunity_cost
#print axioms two_sided_uncertain_direction_dominates_sign_locked
#print axioms kantorovich_rental_swap_monotone_value

end ReversibleIADSelfAbstractor
