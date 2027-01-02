import Gates

namespace FiniteCodes

def bit (r : Row) (i : Nat) : Bool := (r.val >>> i) % 2 == 1
def grade (r : Row) (i : Nat) : Nat := if bit r i then 14 else 2

/-- A finite ticket survives the digital controller's graded cut. -/
def tickets (r : Row) (i : Nat) : Nat :=
  ((List.range 16).filter (fun k => decide (k < grade r i))).length

theorem actual_counts (r : Row) (i : Nat) :
    tickets r i = grade r i ∧ 0 < grade r i ∧ grade r i < 16 := by
  unfold tickets grade
  cases bit r i <;> decide

/-- Two additional fixed paths contribute one count each. -/
def shutters (r : Row) : Prop :=
  grade r 0 + (grade r 3 + 2) ≠ (grade r 1 + 1) + (grade r 2 + 1)

/-- Retention is measured. Launch (second bit set) increases loss
    across the nominal barrier at one or both control levels. -/
def excess (r : Row) : Prop :=
  16 - grade r 1 > 16 - grade r 0 ∨ 16 - grade r 3 > 16 - grade r 2

/-- The public successor bit is read at threshold eight. The second
    input is a hidden preparation. No stochastic transition is used. -/
def visible (r : Row) (i : Nat) := decide (8 ≤ grade r i)
def splitNext (r : Row) : Prop :=
  visible r 0 ≠ visible r 1 ∨ visible r 2 ≠ visible r 3

def parity (a b c d : Bool) := ((a ^^ b) ^^ c) ^^ d
def odd (r : Row) := parity (bit r 0) (bit r 1) (bit r 2) (bit r 3) = true
def hit (a b : Bool) : Nat := if a = b then 1 else 0
def wins (r : Row) (a b c d : Bool) :=
  hit (bit r 0) (a == c) + hit (bit r 1) (a == d) +
  hit (bit r 2) (b == c) + hit (bit r 3) (b == d)

set_option maxRecDepth 4096
set_option maxHeartbeats 4000000

/-- Any local deterministic response can match at most three of the
    four preferred agreement signs of an odd table. -/
theorem local_three : ∀ (r : Row) (a b c d : Bool),
    odd r → wins r a b c d ≤ 3 := by
  unfold odd
  decide

theorem common_bound (r : Row) (h : odd r) (ls : List (Bool × Bool × Bool × Bool)) :
    (ls.map (fun z => wins r z.1 z.2.1 z.2.2.1 z.2.2.2)).sum ≤ 3 * ls.length := by
  induction ls with
  | nil => simp
  | cons z zs ih =>
    have p := local_three r z.1 z.2.1 z.2.2.1 z.2.2.2 h
    simp only [List.map_cons,List.sum_cons,List.length_cons]
    omega

/-- For even parity, fixing the first party's first output determines
    a local strategy matching all four signs. A shared simultaneous
    flip balances the margins. Flipping one side reverses every sign. -/
theorem even_match : ∀ r : Row, ¬ odd r →
    wins r true (bit r 0 == bit r 2) (bit r 0) (bit r 1) = 4 := by
  unfold odd
  decide

def preferred (r : Row) (i : Nat) :=
  if bit r i then grade r i else 16 - grade r i

theorem agreement (r : Row) (i : Nat) : preferred r i = 14 := by
  unfold preferred grade
  cases bit r i <;> decide

/-- At most k adverse count changes per setting. Equality with a local
    bound is inconclusive. No infinite ensemble or zero cell is required. -/
theorem strict_margin (s k : Nat) :
    3 * (16*s) + 4*k < 4*(14*s) ↔ k < 2*s := by omega

/-- When the SAME table is reused, the signs cannot be odd if its
    shutter counts add. No implication for separate tables. -/
theorem shared_implication : ∀ r : Row, odd r → shutters r := by
  unfold odd shutters
  decide

structure World where
  s : Row
  t : Row
  r : Row
  j : Row
  deriving DecidableEq

def same (a : Row) : World := ⟨a,a,a,a⟩
def allFour (w : World) := shutters w.s ∧ excess w.t ∧ splitNext w.r ∧ odd w.j
def noneFour (w : World) := ¬ shutters w.s ∧ ¬ excess w.t ∧ ¬ splitNext w.r ∧ ¬ odd w.j

theorem positive : allFour (same 7) := by
  unfold allFour shutters excess splitNext odd
  decide

theorem negative : noneFour (same 15) ∧ noneFour (same 12) := by
  unfold noneFour shutters excess splitNext odd
  decide

theorem active : visible 12 0 ≠ visible 12 2 ∧
    grade 12 0 < grade 12 2 ∧ grade 12 0 + 1 ≠ grade 12 0 := by decide

#print axioms actual_counts
#print axioms local_three
#print axioms common_bound
#print axioms even_match
#print axioms agreement
#print axioms strict_margin
#print axioms shared_implication
#print axioms positive
#print axioms negative
#print axioms active
end FiniteCodes
