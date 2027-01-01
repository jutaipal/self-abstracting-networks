import CheckpointCount

namespace Wormhole.Nested.Checkpoint
open Wormhole.Nested.Single Wormhole.Nested.Stop

def falling : List Nat → Prop
  | [] => True
  | c::cs => (∀ x ∈ cs, x ≤ c) ∧ falling cs

/-- A smaller next charge makes declining then at least as risky as declining
now on the no-gain path. The two extreme cutoffs suffice on that path. -/
theorem extremes (a g : Nat) {c cs} (h : falling (c::cs)) :
    worst a g (c::cs) = min (max a (g-c)) (a+(c::cs).sum) := by
  induction cs generalizing c a with
  | nil => simp only [worst,stopRisk,List.sum_cons,List.sum_nil,Nat.add_zero]
  | cons b bs ih =>
    have le := h.1 b (by simp)
    rw [worst,stopRisk,ih _ h.2]
    simp only [List.sum_cons]
    omega

theorem continuation (a g : Nat) {c cs} (h : falling (c::cs)) :
    worst (a+c) g cs < stopRisk a g (c::cs) ↔ a + (c::cs).sum < g-c := by
  cases cs with
  | nil => simp only [worst,stopRisk,List.sum_cons,List.sum_nil]; omega
  | cons b bs =>
    have le := h.1 b (by simp)
    rw [extremes _ _ h.2,stopRisk]
    simp only [List.sum_cons]
    omega

def bills (p : Price) (z : Cursor) := (blocks z).map (fun k => p.work*(1+2*k))

theorem ordered (p : Price) (n r h : Nat) :
    let xs := (pack n r h).map (fun k => p.work*(1+2*k))
    falling xs ∧ ∀ x ∈ xs, x ≤ p.work*(1+2*min h (width r)) := by
  induction n generalizing r h with
  | zero => simp [pack,falling]
  | succ n ih =>
    rw [pack]
    split
    · simp [falling]
    · obtain ⟨fall,small⟩ := ih (r-1) (h-min h (width r))
      have le : p.work * (1+2*min (h-min h (width r)) (width (r-1))) ≤
          p.work * (1+2*min h (width r)) :=
        Nat.mul_le_mul_left _ (by unfold width; omega)
      simp only [List.map_cons,falling,List.mem_cons]
      exact ⟨⟨fun x hx => Nat.le_trans (small x hx) le,fall⟩,
        fun x hx => hx.elim (fun eq => Nat.le_of_eq eq) (fun ht => Nat.le_trans (small x ht) le)⟩

theorem sum_prices (p : Price) (ks : Plan) :
    (ks.map (fun k => p.work*(1+2*k))).sum = p.work*(ks.length+2*ks.sum) := by
  induction ks with
  | nil => simp
  | cons k ks ih =>
    rw [List.map_cons,List.sum_cons,ih,← Nat.mul_add,List.sum_cons,List.length_cons]
    congr 1
    omega

def takeBlock (p : Price) (a g : Nat) (z : Cursor) :=
  decide (a + p.work*(z.n+2*z.h) < g - p.work*(1+2*headSize z))

theorem threshold {z : Cursor} (ok : Exact z) (nz : z.h ≠ 0) (a g : Nat) (p : Price) :
    takeBlock p a g z = true ↔
    worst (a+p.work*(1+2*headSize z)) g (bills p (tail z)) < stopRisk a g (bills p z) := by
  have f : falling (bills p z) := (ordered p z.n z.r z.h).1
  have sum : (bills p z).sum = p.work*(z.n+2*z.h) := by
    unfold bills
    rw [sum_prices,ok.1,ok.2.1]
  have cons : bills p z = p.work*(1+2*headSize z) :: bills p (tail z) := by
    unfold bills
    rw [unfold_blocks ok nz,List.map_cons]
  rw [cons] at f sum ⊢
  rw [continuation _ _ f,sum]
  exact decide_eq_true_iff

/-- Every live action attains the game's minimax value. No lookahead
enumeration of future blocks or histories is used to take the decision. -/
theorem optimal_action {z : Cursor} (ok : Exact z) (nz : z.h ≠ 0) (a g : Nat) (p : Price) :
    worst a g (bills p z) =
      if takeBlock p a g z then
        worst (a+p.work*(1+2*headSize z)) g (bills p (tail z))
      else stopRisk a g (bills p z) := by
  have eq := threshold ok nz a g p
  have cons : bills p z = p.work*(1+2*headSize z) :: bills p (tail z) := by
    unfold bills
    rw [unfold_blocks ok nz,List.map_cons]
  rw [cons] at eq ⊢
  rw [worst]
  split
  next yes => exact Nat.min_eq_right (Nat.le_of_lt (eq.mp yes))
  next no => exact Nat.min_eq_left (Nat.le_of_not_gt (fun h => no (eq.mpr h)))

/-- Fixed reference warning. Suppose an unseen drop of size g can happen
one probe after the policy would give up on a plateau. Its regret to an
all-probe oracle is at least the regret of never starting, plus fees. -/
theorem plateau (g unit k fees : Nat) :
    g-unit ≤ unit*k + fees + g - unit*(k+1) := by
  rw [Nat.mul_add,Nat.mul_one]
  omega

end Wormhole.Nested.Checkpoint
