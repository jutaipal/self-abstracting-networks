import Examples

/-! A price-blind policy cannot work, even for a complete finite dataset.
The work schedule and all feasibility tests are identical across the two jobs. -/

namespace Wormhole.Examples
open Synthesis

def bestWith (d : Job) (keep : Bool) : Prop :=
  ∃ z f, z.keep = keep ∧ allowed d z f ∧
    ∀ t g, allowed d t g → code d z f ≤ code d t g

theorem low_rent_forces {k : Bool} (h : bestWith (demo 57 1 6) k) : k = true := by
  obtain ⟨z,f,hz,ok,minimum⟩ := h
  have cap := minimum _ _ (run_chosen demo_keep).1
  have val : code (demo 57 1 6) winner (body (demo 57 1 6) winner) = 84 := by decide
  cases hk : k with
  | true => rfl
  | false =>
    have lower := no_storage_floor z f ok (hz.trans hk)
    omega

theorem high_rent_forces {k : Bool} (h : bestWith (demo 57 1 30) k) : k = false := by
  obtain ⟨z,f,hz,ok,minimum⟩ := h
  let temp : Schedule := { winner with keep := false }
  let alt := body (demo 52 1 6) temp
  have cheap : allowed (demo 57 1 30) temp alt := by
    have h0 := (run_chosen demo_inline).1
    exact ⟨h0.1,h0.2.1,h0.2.2.1,Nat.le_trans h0.2.2.2 (by decide)⟩
  have cap := minimum temp alt cheap
  have val : code (demo 57 1 30) temp alt = 94 := by decide
  cases hk : k with
  | false => rfl
  | true =>
    have useKeep := hz.trans hk
    have cost : code (demo 57 1 30) z f = code (demo 57 1 6) z f + 24 := by
      simp only [code, useKeep, ↓reduceIte, demo]
      omega
    have low := concrete_global z f ok
    omega

set_option maxRecDepth 8192 in
set_option maxHeartbeats 4000000 in
theorem both_attained :
    bestWith (demo 57 1 6) true ∧ bestWith (demo 57 1 30) false := by
  have hi : run (demo 57 1 30) = .chosen {winner with keep := false} := by decide
  exact ⟨⟨_,_,rfl,(run_chosen demo_keep).1,(run_chosen demo_keep).2.1⟩,
         ⟨_,_,rfl,(run_chosen hi).1,(run_chosen hi).2.1⟩⟩

/-- No rule observing just D, B and e can be correct at both prices.
Even the other decisions and the curve may adapt to the storage price. -/
theorem price_blind_impossible :
    ¬∃ policy : List Row → Nat → Nat → Bool,
      ∀ rent, bestWith (demo 57 1 rent) (policy data 57 1) := by
  rintro ⟨policy,h⟩
  have a := low_rent_forces (h 6)
  have b := high_rent_forces (h 30)
  simp [a] at b

end Wormhole.Examples
