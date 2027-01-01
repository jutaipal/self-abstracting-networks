/-
An indexed cover and an unrestricted binary decision tree.
The availability and price of the selector are explicit modelling assumptions.
A leaf can name a shared executable graph. This construction does not inline it.
-/
namespace BinaryDispatch

variable {X A : Type}

inductive Tree (X A : Type) where
  | leaf (a : A)
  | node (question : X → Bool) (yes no : Tree X A)

def run (x : X) : Tree X A → A
  | .leaf a => a
  | .node q yes no => if q x then run x yes else run x no

def depth : Tree X A → Nat
  | .leaf _ => 0
  | .node _ l r => max (depth l) (depth r) + 1

def slots : Tree X A → Nat
  | .leaf _ => 1
  | .node _ l r => slots l + slots r

def nodes : Tree X A → Nat
  | .leaf _ => 0
  | .node _ l r => nodes l + nodes r + 1

theorem full_binary (t : Tree X A) : nodes t + 1 = slots t := by
  induction t with
  | leaf _ => rfl
  | node _ l r hl hr =>
    rw [nodes, slots, ← hl, ← hr, ← Nat.add_assoc (nodes l + 1), Nat.add_right_comm (nodes l) 1 (nodes r)]

theorem capacity (t : Tree X A) : slots t ≤ 2 ^ depth t := by
  induction t with
  | leaf _ => exact Nat.le_refl 1
  | node _ l r hl hr =>
    rw [slots, depth, Nat.pow_succ, Nat.mul_two]
    exact Nat.add_le_add
      (Nat.le_trans hl (Nat.pow_le_pow_right (by decide) (Nat.le_max_left _ _)))
      (Nat.le_trans hr (Nat.pow_le_pow_right (by decide) (Nat.le_max_right _ _)))

/-- Build a balanced decoder for slots [base, base + 2^d).
    Values beyond the actual library size are padding and never selected. -/
def compile (pick : X → Nat) (entry : Nat → A) : Nat → Nat → Tree X A
  | 0, base => .leaf (entry base)
  | d+1, base => .node (fun x => decide (pick x < base + 2^d))
      (compile pick entry d base) (compile pick entry d (base + 2^d))

theorem shape (pick : X → Nat) (entry : Nat → A) (d base : Nat) :
    depth (compile pick entry d base) = d ∧ slots (compile pick entry d base) = 2^d := by
  induction d generalizing base with
  | zero => exact ⟨rfl, rfl⟩
  | succ d ih =>
    obtain ⟨hl, hsl⟩ := ih base
    obtain ⟨hr, hsr⟩ := ih (base + 2^d)
    rw [compile, depth, slots, hl, hr, Nat.max_self, hsl, hsr, Nat.pow_succ, Nat.mul_two]
    exact ⟨rfl, rfl⟩

theorem run_compile (pick : X → Nat) (entry : Nat → A) (x : X) (d base : Nat)
    (lo : base ≤ pick x) (hi : pick x < base + 2^d) :
    run x (compile pick entry d base) = entry (pick x) := by
  induction d generalizing base with
  | zero =>
    have he : base = pick x := Nat.le_antisymm lo (Nat.le_of_lt_succ hi)
    exact congrArg entry he
  | succ d ih =>
    simp only [compile, run, decide_eq_true_eq]
    split
    next h => exact ih base lo h
    next h =>
      rw [Nat.pow_succ, Nat.mul_two, ← Nat.add_assoc] at hi
      exact ih (base + 2^d) (Nat.le_of_not_gt h) hi

/-- Construct an actual selector and decoding table from a tree, without choice. -/
theorem recover (t : Tree X A) :
    ∃ (pick : X → Nat) (entry : Nat → A), ∀ x,
       pick x < slots t ∧ entry (pick x) = run x t := by
  induction t with
  | leaf a => exact ⟨fun _ => 0, fun _ => a, fun _ => ⟨Nat.lt_succ_self 0, rfl⟩⟩
  | node q l r hl hr =>
    obtain ⟨il, al, hil⟩ := hl
    obtain ⟨ir, ar, hir⟩ := hr
    refine ⟨fun x => if q x then il x else slots l + ir x,
      fun j => if j < slots l then al j else ar (j - slots l), ?_⟩
    intro x
    obtain ⟨bl, el⟩ := hil x
    obtain ⟨br, er⟩ := hir x
    have ge : ¬ slots l + ir x < slots l := Nat.not_lt.mpr (Nat.le_add_right _ _)
    cases h : q x
    · simp only [h, run, slots, Bool.false_eq_true, ↓reduceIte, ge, Nat.add_sub_cancel_left]
      exact ⟨Nat.add_lt_add_left br _, er⟩
    · simp only [h, run, slots, ↓reduceIte, bl]
      exact ⟨Nat.lt_add_right _ bl, el⟩

/-- The relation can include a different set of acceptable answers for
    every task. The selector is provided or computed separately. -/
def Indexed (fits : X → A → Prop) (k : Nat) :=
  ∃ (pick : X → Nat) (entry : Nat → A), ∀ x, pick x < k ∧ fits x (entry (pick x))

theorem depth_iff (fits : X → A → Prop) (d : Nat) :
    (∃ t : Tree X A, depth t ≤ d ∧ ∀ x, fits x (run x t)) ↔ Indexed fits (2 ^ d) := by
  constructor
  · rintro ⟨t, hd, ht⟩
    obtain ⟨pick, entry, h⟩ := recover t
    refine ⟨pick, entry, fun x => ?_⟩
    have cap := Nat.le_trans (capacity t) (Nat.pow_le_pow_right (by decide) hd)
    exact ⟨Nat.lt_of_lt_of_le (h x).1 cap, (h x).2.symm ▸ ht x⟩
  · rintro ⟨pick, entry, h⟩
    refine ⟨compile pick entry d 0, Nat.le_of_eq (shape pick entry d 0).1, fun x => ?_⟩
    have hi := (h x).1
    rw [run_compile pick entry x d 0 (Nat.zero_le _) (by rwa [Nat.zero_add])]
    exact (h x).2

#print axioms full_binary
#print axioms capacity
#print axioms shape
#print axioms run_compile
#print axioms recover
#print axioms depth_iff
end BinaryDispatch
