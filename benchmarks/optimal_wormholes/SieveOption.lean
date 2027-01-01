import PeelingPrice

namespace Wormhole.Sieve

/-- Worlds consistent with pre-peel information. All losses are measured
on the intended deployment horizon in common integer units. Include the
code, incremental use and retained-state charges in 'candidate'. -/
structure Outcome where
  weight : Nat
  prior : Nat
  candidate : Nat
  feasible : Bool

def retained (w : Outcome) :=
  if w.feasible then min w.prior w.candidate else w.prior

def saving (w : Outcome) := w.prior - retained w

def sumOn (ws : List Outcome) (f : Outcome → Nat) :=
  (ws.map fun w => w.weight * f w).sum

def mass (ws : List Outcome) := (ws.map Outcome.weight).sum

theorem savings_partition (ws : List Outcome) :
    sumOn ws retained + sumOn ws saving = sumOn ws Outcome.prior := by
  induction ws with
  | nil => rfl
  | cons w ws ih =>
    have le : retained w ≤ w.prior := by
      unfold retained
      split
      · exact Nat.min_le_left _ _
      · exact Nat.le_refl _
    have eq : w.weight * retained w + w.weight * saving w = w.weight * w.prior := by
      rw [← Nat.mul_add,saving,Nat.add_sub_of_le le]
    simp only [sumOn,List.map_cons,List.sum_cons] at ih ⊢
    omega

/-- Before seeing the new features, the option to keep the cheaper feasible
output is strictly valuable exactly above the expected all-in search charge.
Weights can be conditional on first-pass data. No statistical law is assumed. -/
theorem presearch_iff (ws : List Outcome) (gate fit verify : Nat) :
    sumOn ws retained + mass ws * (gate + fit + verify) < sumOn ws Outcome.prior ↔
    mass ws * (gate + fit + verify) < sumOn ws saving := by
  have h := savings_partition ws
  omega

/-- This includes the cost of a decision in cases where no fit is bought.
The second threshold is amortised only over cases actually opened. -/
theorem routing_iff (allCount opened gate setupFee gross : Nat) :
    allCount*gate + opened*setupFee < gross ↔
    opened*setupFee < gross - allCount*gate := by omega

/-- Exact adjacent-exchange rule. A success must end the search, the
second arm must be run on every failure, and charges cannot change with order.
The two success sets may overlap. -/
theorem two_orders {w a b : Nat} (ha : a ≤ w) (hb : b ≤ w) (ca cb : Nat) :
    w*ca + (w-a)*cb < w*cb + (w-b)*ca ↔ b*ca < a*cb := by
  have h1 := Nat.mul_le_mul_right cb ha
  have h2 := Nat.mul_le_mul_right ca hb
  rw [Nat.mul_sub_right_distrib,Nat.mul_sub_right_distrib]
  omega

/-- Once two arms can share work, a stand-alone ranking need not be optimal.
A costs five and solves seven of ten. B costs four and solves five.
Four setup units are shared, so B is free after A and A costs one after B. -/
theorem shared_setup_changes_order :
    5*5 < 7*4 ∧ 10*5+(10-7)*0 > 10*4+(10-5)*1 := by decide

/-- More expressive primitives may be preferred just by renaming them.
State the required residual saving at the actual code-length difference. -/
theorem language_threshold (base residual extra work : Nat) :
    residual + extra + work < base ↔ extra + work < base - residual := by omega

end Wormhole.Sieve
