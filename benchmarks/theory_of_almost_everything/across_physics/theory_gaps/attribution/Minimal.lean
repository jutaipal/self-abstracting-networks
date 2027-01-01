import Std

/-!
A sharp lower bound in a specified menu of paired experiments.
All probabilities are exact counts out of 64 equally weighted bit assignments.
Fresh redrawing uses an independent fair bit; the detector-only model uses
those two fresh bits directly, since its internal inputs are irrelevant.
-/
namespace Minimal

inductive Source where
  | constant | first | second | relation | fresh | detector
  deriving DecidableEq, Repr

inductive Test where
  | passive | left | right | both | tap
  deriving DecidableEq, Repr

open Source Test

def read (s : Source) (a b c : Bool) : Bool :=
  match s with
  | constant => false
  | first => a
  | second => b
  | relation => a ^^ b
  | fresh | detector => c

def pair (s : Source) (e : Test) (a b c d f g : Bool) : Bool × Bool :=
  let y := read s a b c
  let z := match e with
    | passive => read s d f g
    | left => read s a f g
    | right => read s d b g
    | both => read s a b g
    | tap => if s = detector then g else y
  (y,z)

def count (p : Bool → Nat) := p false + p true

def law (s : Source) (e : Test) (x : Bool × Bool) : Nat :=
  count fun a => count fun b => count fun c => count fun d => count fun f => count fun g =>
    if pair s e a b c d f g = x then 1 else 0

/-- Derived table of complete two-bit laws. -/
def same (s : Source) (e : Test) : Bool :=
  match s with
  | constant => true
  | first => e == left || e == both || e == tap
  | second => e == right || e == both || e == tap
  | relation => e == both || e == tap
  | fresh => e == tap
  | detector => false

def table (s : Source) (e : Test) (x : Bool × Bool) : Nat :=
  if s = constant then (if x = (false,false) then 64 else 0)
  else if same s e then (if x.1 = x.2 then 32 else 0)
  else 16

set_option maxHeartbeats 3000000 in
theorem enumerate (s : Source) (e : Test) : law s e = table s e := by
  funext x
  obtain ⟨i,j⟩ := x
  cases s <;> cases e <;> cases i <;> cases j <;> decide

/-- Mean disagreement in sixty-fourths. -/
def score (s : Source) (e : Test) := law s e (true,false) + law s e (false,true)

theorem score_eq (s : Source) (e : Test) :
    score s e = if same s e then 0 else 32 := by
  unfold score
  rw [enumerate]
  cases s <;> cases e <;> decide

/-- For every indispensable probe there is a pair with identical complete
laws on ALL other probes. This also blocks repetition or adaptive choice
among remaining tests with independent resets. -/
def witness : Test → Source × Source
  | left => (first,relation)
  | right => (second,relation)
  | both => (relation,fresh)
  | tap => (fresh,detector)
  | passive => (constant,constant)

theorem missing (k : Test) (hk : k ≠ passive) :
    (witness k).1 ≠ (witness k).2 ∧
    ∀ e, e ≠ k → law (witness k).1 e = law (witness k).2 e := by
  constructor
  · cases k <;> first | contradiction | decide
  · intro e ne
    rw [enumerate, enumerate]
    cases k <;> cases e <;> first | contradiction | rfl

def Separates (usable : Test → Prop) : Prop :=
  ∀ s t, (∀ e, usable e → law s e = law t e) → s = t

def code (s : Source) := (same s left, same s right, same s both, same s tap)

theorem unique (s t : Source) (h : code s = code t) : s = t := by
  cases s <;> cases t <;> first | rfl | (revert h; decide)

theorem minimal (usable : Test → Prop) :
    Separates usable ↔ ∀ k, k ≠ passive → usable k := by
  constructor
  · intro h k hk
    apply Classical.byContradiction
    intro absent
    obtain ⟨ne,eq⟩ := missing k hk
    exact ne (h _ _ fun e he => eq e (fun d => absent (d ▸ he)))
  · intro h s t eq
    have hs (e : Test) (he : e ≠ passive) : same s e = same t e := by
      have de : score s e = score t e := by
        unfold score
        rw [eq e (h e he)]
      rw [score_eq,score_eq] at de
      cases a : same s e <;> cases b : same t e <;> simp_all
    apply unique
    unfold code
    rw [hs left (by decide), hs right (by decide), hs both (by decide), hs tap (by decide)]

/-- The record of no observed differences has positive count in every
model for any finite list of independent pairs. Thus finite certainty about
the source is stronger than separation of probability laws. -/
def zeros (s : Source) : List Test → Nat
  | [] => 1
  | e :: rest => law s e (false,false) * zeros s rest

theorem no_finite_certainty (s : Source) (p : List Test) : 0 < zeros s p := by
  induction p with
  | nil => exact Nat.zero_lt_one
  | cons e rest ih =>
    rw [zeros,enumerate]
    apply Nat.mul_pos _ ih
    cases s <;> cases e <;> decide

#print axioms enumerate
#print axioms score_eq
#print axioms missing
#print axioms unique
#print axioms minimal
#print axioms no_finite_certainty
end Minimal
