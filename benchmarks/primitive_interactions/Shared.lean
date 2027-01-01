import Measurements

namespace Measured
set_option maxRecDepth 8192
set_option maxHeartbeats 8000000

def size (m : Nat) : Nat := ((List.range 6).filter (fun b => m.testBit b)).length

/-- The original trial tables record SSE on a common set of days per task. -/
def screenOK (r : Nat × Nat) : Bool :=
  decide (0 < r.2 ∧ 10000 * r.1 ≤ 10201 * r.2)

def initial : List Nat :=
  (early.filter (fun row => row.2.all screenOK)).map Prod.fst

theorem original_complete :
    early.map Prod.fst = List.range 64 ∧
    early.all (fun r => r.2.length == 9) = true := by decide

theorem initial_survivors : initial = [15,31,47,63] := by decide

theorem four_is_minimum :
    15 ∈ initial ∧ size 15 = 4 ∧ ∀ m ∈ initial, m ≠ 15 → 4 < size m := by
  rw [initial_survivors]
  have h : size 31 = 5 ∧ size 47 = 5 ∧ size 63 = 6 := by decide
  refine ⟨by simp, by decide, ?_⟩
  intro m hm hn
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
  rcases hm with rfl | rfl | rfl | rfl <;> omega

/-- Later files record RMSE directly. Missing trials can only disqualify a
survivor. Compare the optimistic and conservative limits for every survivor. -/
def laterOK (r : Nat × Nat) : Bool :=
  decide (0 < r.2 ∧ 100 * r.1 ≤ 101 * r.2)

def allowed (requireComplete : Bool) : List Nat :=
  (later.filter (fun row =>
    row.2.all laterOK && (!requireComplete || row.2.length == 24))).map Prod.fst

theorem later_coverage : later.map Prod.fst = initial ∧
    later.map (fun row => row.2.length) = [15,24,24,24] := by
  rw [initial_survivors]
  decide

theorem both_limits : allowed false = [47,63] ∧ allowed true = [47,63] := by decide

/-- Applies to *every* completion respecting the measurements. -/
theorem robust_minimum (pass : Nat → Prop)
    (lower : ∀ m ∈ allowed true, pass m) (upper : ∀ m, pass m → m ∈ allowed false) :
    pass 47 ∧ size 47 = 5 ∧ ∀ m, pass m → m ≠ 47 → 5 < size m := by
  rw [both_limits.2] at lower
  rw [both_limits.1] at upper
  refine ⟨lower 47 (by simp), by decide, ?_⟩
  intro m hm hn
  have h := upper m hm
  simp only [List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with h | h
  · exact False.elim (hn h)
  · subst m
    decide

/-- The gate on the NOx 1601 fit appears iff both Q and H are loaded
and at least two of L, F and T are loaded. G has no effect on this event. -/
def gateRule (m : Nat) : Bool :=
  m.testBit 0 && m.testBit 1 &&
  ((m.testBit 2 && m.testBit 3) || (m.testBit 2 && m.testBit 5) ||
   (m.testBit 3 && m.testBit 5))

theorem gate_pattern : (List.range 64).filter gateRule = reached := by decide

theorem pair_insufficient : gateRule 3 = false ∧ gateRule 15 = true ∧
    reached.all (fun m => decide (4 ≤ size m)) = true := by decide

/-- These inequalities price the same NOx candidate, using shared parameters
or transmitting coefficients. The 72-bit header is already in each payload. -/
theorem gate_costs :
    400 + 1 < 387 + 1 + 4*4 ∧
    387 + 1 + 4*2 < 400 + 1 ∧
    400 + 1 + 222 < 387 + 1 + 4*2 + 369 := by decide

#print axioms four_is_minimum
#print axioms robust_minimum
#print axioms both_limits
#print axioms gate_pattern

end Measured
