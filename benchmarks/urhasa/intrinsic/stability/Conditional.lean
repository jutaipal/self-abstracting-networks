import Std
namespace Conditional
-- One term in one environment. Signed excess bits of full over muted.
-- The two equal-length time blocks may each be replayed twice or omitted.
def reserve (a b : Int) := 2 * max 0 (max a b)

theorem exact (a b p : Int) :
    reserve a b ≤ p ↔ 0 ≤ p ∧ 2*a ≤ p ∧ a+b ≤ p ∧ 2*b ≤ p := by
  unfold reserve
  omega

-- Each context may independently choose either half and whether to mute.
def scenario (a b v : Int) := v = 0 ∨ v = 2*a ∨ v = a+b ∨ v = 2*b

theorem witness (a b : Int) : scenario a b (reserve a b) := by
  unfold scenario reserve
  omega

theorem bounds (a b v : Int) (h : scenario a b v) : v ≤ reserve a b := by
  unfold scenario at h
  unfold reserve
  omega

theorem twoEnvironments (a b c d p : Int) :
    reserve a b + reserve c d ≤ p ↔
    ∀ u v, scenario a b u → scenario c d v → u + v ≤ p := by
  constructor
  · intro h u v hu hv
    have := bounds a b u hu
    have := bounds c d v hv
    omega
  · intro h
    exact h _ _ (witness a b) (witness c d)

theorem poolingUndercharges (a b c d : Int) :
    reserve (a+c) (b+d) ≤ reserve a b + reserve c d := by
  unfold reserve
  omega

theorem cancellation : reserve (5 + (-5)) ((-5) + 5) = 0 ∧
    reserve 5 (-5) + reserve (-5) 5 = 20 := by decide

-- Combine term prices only for the additive audit ledger.
theorem additive (xs : List (Int × Int)) :
    (xs.map Prod.fst).sum ≤ (xs.map Prod.snd).sum
    → ∀ k : Int, (xs.map Prod.fst).sum + k ≤ (xs.map Prod.snd).sum + k := by
  intros
  omega

-- Replace this coarse additive assumption by an explicit interaction bound.
theorem joint (loss ledger envelope slack : Int)
    (h : loss ≤ ledger + slack) (b : ledger ≤ envelope) :
    loss ≤ envelope + slack := by omega

theorem fixedBudget (cost work err B e : Nat) (native price limit : Int) :
    (work + cost ≤ B ∧ err ≤ e ∧ native + price ≤ limit) ↔
    (work ≤ B ∧ cost ≤ B - work ∧ err ≤ e ∧ price ≤ limit - native) := by omega
end Conditional

namespace Conditional
inductive Ledger : List Int → List Int → Prop
| empty : Ledger [] []
| push {a b c d u v : Int} {xs ys : List Int} :
    scenario a b u → scenario c d v → Ledger xs ys →
    Ledger ((u+v) :: xs) ((reserve a b + reserve c d) :: ys)

theorem sharpLedger {xs ys : List Int} (h : Ledger xs ys) :
    xs.sum ≤ ys.sum ∧ Ledger ys ys := by
  induction h with
  | empty => exact ⟨Int.le_refl _,Ledger.empty⟩
  | @push a b c d u v xs ys hu hv _ ih =>
    have h1 := (twoEnvironments a b c d _).mp (Int.le_refl _) u v hu hv
    exact ⟨Int.add_le_add h1 ih.1, Ledger.push (witness a b) (witness c d) ih.2⟩
end Conditional
