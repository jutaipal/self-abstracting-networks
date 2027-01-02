import Std

namespace FiniteCodes
/-- Integer mask, least significant bit at 00. -/
abbrev Row := Fin 16

inductive Lang where
  | nand | nor | flat
  deriving DecidableEq, Repr
open Lang

def op (l : Lang) (a b : Row) : Row :=
  let both := if l = nand then a.val &&& b.val else a.val ||| b.val
  ⟨(15 ^^^ both) % 16, by omega⟩

/-- The tree API has two gate dialects. The literal dialect instead
    executes exactly one table lookup. -/
inductive Tree where
  | x | y | g (a b : Tree)
open Tree

def run (l : Lang) : Tree → Row
  | x => 12
  | y => 10
  | g a b => op l (run l a) (run l b)

def gates : Tree → Nat
  | x | y => 0
  | g a b => gates a + gates b + 1

def length : Tree → Nat
  | x | y => 2
  | g a b => length a + length b + 1

theorem prefix_length (a : Tree) : length a = 2 + 3 * gates a := by
  induction a with
  | x | y => rfl
  | g a b ha hb => simp only [length,gates]; omega

def cost (l : Lang) (r : Row) : Nat :=
  match l with
  | nand => [5,6,5,1,5,1,5,1,3,5,0,2,0,2,3,2][r.val]!
  | nor => [2,1,2,1,2,1,5,6,3,5,0,5,0,5,3,5][r.val]!
  | flat => 1

def body (l : Lang) (r : Row) : Nat :=
  if l = flat then 4 else 2 + 3 * cost l r

set_option maxRecDepth 4096
set_option maxHeartbeats 4000000

/-- A lower-bound certificate checked over every possible pair of
    children. A missed shorter program would violate this inequality. -/
theorem triangle (l : Lang) (a b : Row) :
    cost l (op l a b) ≤ cost l a + cost l b + 1 := by
  revert a b
  cases l <;> decide

theorem lower (l : Lang) (h : l ≠ flat) (a : Tree) : cost l (run l a) ≤ gates a := by
  induction a with
  | x => cases l <;> first | contradiction | decide
  | y => cases l <;> first | contradiction | decide
  | g a b ha hb =>
    exact Nat.le_trans (triangle l _ _) (Nat.add_le_add_right (Nat.add_le_add ha hb) 1)

theorem lower_bits (l : Lang) (h : l ≠ flat) (a : Tree) : body l (run l a) ≤ length a := by
  have bound := lower l h a
  rw [prefix_length,body,if_neg h]
  omega

#print axioms prefix_length
#print axioms triangle
#print axioms lower
#print axioms lower_bits
end FiniteCodes
