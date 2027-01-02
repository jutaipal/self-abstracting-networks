import Std

namespace Refresh.Design

inductive Route where | G | O | I | GO | silent deriving DecidableEq
open Route
abbrev Setting := Bool × Bool × Bool
def signal (r : Route) (a : Setting) : Bool :=
  match r with
  | G => a.1
  | O => a.2.1
  | I => a.2.2
  | GO => xor a.1 a.2.1
  | silent => false

/-- Polarity is fixed between comparisons but unknown to the observer. -/
def level (r : Route) (reverse : Bool) (a : Setting) : Int :=
  if r = silent then 0 else if xor (signal r a) reverse then 1 else -1

def code (r : Route) (rev : Bool) (a b : Setting) : Int :=
  level r rev a - level r rev b

def a₀ : Setting := (false,false,false)
def a₁ : Setting := (true,false,true)
def b₀ : Setting := (false,false,true)
def b₁ : Setting := (false,true,false)

def signature (r : Route) (rev : Bool) :=
  (code r rev a₀ a₁, code r rev b₀ b₁)

theorem one_fails (a b : Setting) :
    code G false a b = 0 ∨ code O false a b = 0 ∨ code GO false a b = 0 := by
  rcases a with ⟨g,o,i⟩
  rcases b with ⟨h,p,j⟩
  cases g <;> cases o <;> cases h <;> cases p <;> cases i <;> cases j <;> decide

theorem two_work (r s : Route) (u v : Bool)
    (same : signature r u = signature s v) : r = s := by
  cases r <;> cases s <;> cases u <;> cases v <;> revert same <;> decide

/-- Each contrast in the audit has magnitude zero or at least 16
    tickets out of 64. A per-arm error of three costs six per contrast.
    Use the closest sign with a dead zone around zero. -/
def digit (x : Int) : Int := if x > 8 then 2 else if x < -8 then -2 else 0
def fits (c y : Int) : Prop :=
  ∃ gain : Int, 8 ≤ gain ∧ gain*c - 6 ≤ y ∧ y ≤ gain*c + 6

theorem stable (r : Route) (u : Bool) (a b : Setting) (y : Int)
    (h : fits (code r u a b) y) : digit y = code r u a b := by
  have trit : code r u a b = -2 ∨ code r u a b = 0 ∨ code r u a b = 2 := by
    unfold code level
    by_cases e : r = silent
    · simp [e]
    · simp only [if_neg e]; split <;> split <;> decide
  obtain ⟨k,kmin,l,h⟩ := h
  unfold digit
  rcases trit with e|e|e <;> rw [e] at l h ⊢ <;> split <;> first | omega | (split <;> omega)

theorem robust (r s : Route) (u v : Bool) (x y : Int)
    (hx : fits (signature r u).1 x) (hy : fits (signature r u).2 y)
    (kx : fits (signature s v).1 x) (ky : fits (signature s v).2 y) : r = s := by
  apply two_work r s u v
  exact Prod.ext ((stable r u a₀ a₁ x hx).symm.trans (stable s v a₀ a₁ x kx))
    ((stable r u b₀ b₁ y hy).symm.trans (stable s v b₀ b₁ y ky))

/-- At error four, even all settings share a possible record with the
    no-response world. This witness is at arm level, before differencing. -/
theorem touching (a : Setting) :
    let truth := 32 + 8 * level GO false a
    ∃ y : Int, truth - 4 ≤ y ∧ y ≤ truth + 4 ∧ 32 - 4 ≤ y ∧ y ≤ 32 + 4 := by
  rcases a with ⟨g,o,i⟩
  intro truth
  refine ⟨32 + 4 * level GO false (g,o,i),?_⟩
  cases g <;> cases o <;> cases i <;> decide

#print axioms one_fails
#print axioms two_work
#print axioms stable
#print axioms robust
#print axioms touching
end Refresh.Design
