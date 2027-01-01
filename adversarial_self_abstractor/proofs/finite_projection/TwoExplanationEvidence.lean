/-
All masses are nonnegative integers in units of 1/Z.
Each data outcome has its null mass and the list of Kraft masses of
the distinct codewords that decode to it. Each codeword is charged
exactly once. No independence of the proposed explanations is used.
-/
namespace TwoExplanationEvidence

structure Outcome where
  nullMass : Nat
  words : List Nat

def hits (price : Nat) (words : List Nat) :=
  (words.filter fun w => decide (price ≤ w)).length

theorem hits_bound (price : Nat) (words : List Nat) :
    hits price words * price ≤ words.sum := by
  induction words with
  | nil =>
    change 0 * price ≤ 0
    rw [Nat.zero_mul]
    exact Nat.le_refl _
  | cons w ws ih =>
    unfold hits at ih ⊢
    rw [List.sum_cons, List.filter_cons]
    split
    next h =>
      rw [List.length_cons, Nat.succ_mul, Nat.add_comm]
      exact Nat.add_le_add (of_decide_eq_true h) ih
    next _ => exact Nat.le_trans ih (Nat.le_add_left _ _)

/-- Null mass of one outcome if m descriptions of that outcome each
    have Kraft mass at least 2^b times its null mass. -/
def flagged (m b : Nat) (r : Outcome) :=
  if m ≤ hits (2^b * r.nullMass) r.words then r.nullMass else 0

theorem one_outcome (m b : Nat) (r : Outcome) :
    m * 2^b * flagged m b r ≤ r.words.sum := by
  unfold flagged
  split
  next h =>
    rw [Nat.mul_assoc]
    exact Nat.le_trans (Nat.mul_le_mul_right _ h) (hits_bound _ _)
  next _ =>
    rw [Nat.mul_zero]
    exact Nat.zero_le _

theorem multiple_bound (m b : Nat) (outcomes : List Outcome) :
    m * 2^b * (outcomes.map (flagged m b)).sum ≤
    (outcomes.map (fun r => r.words.sum)).sum := by
  induction outcomes with
  | nil => rw [List.map_nil, List.sum_nil, Nat.mul_zero]; exact Nat.zero_le _
  | cons r rs ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [Nat.mul_add]
    exact Nat.add_le_add (one_outcome m b r) ih

theorem two_bound (b Z : Nat) (outcomes : List Outcome)
    (kraft : (outcomes.map (fun r => r.words.sum)).sum ≤ Z) :
    2^(b+1) * (outcomes.map (flagged 2 b)).sum ≤ Z := by
  rw [Nat.pow_succ, Nat.mul_comm (2^b) 2]
  exact Nat.le_trans (multiple_bound 2 b outcomes) kraft

/-- The two matching gains cannot generally be added.
    One null event of probability 1/32, with two words each of
    mass 1/4 and a third word of mass 1/2 for the other event.
    Both tied descriptions save 3 bits. -/
theorem concrete :
    let os : List Outcome := [⟨1,[8,8]⟩, ⟨31,[16]⟩]
    (os.map Outcome.nullMass).sum = 32 ∧
    (os.map (fun r => r.words.sum)).sum = 32 ∧
    (os.map (flagged 2 3)).sum = 1 ∧
    32 < 2^(2*3) * (os.map (flagged 2 3)).sum := by decide

#print axioms hits_bound
#print axioms one_outcome
#print axioms multiple_bound
#print axioms two_bound
#print axioms concrete
end TwoExplanationEvidence
