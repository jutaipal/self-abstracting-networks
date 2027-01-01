import Std

/-! Two limits on proposed explanations. All costs are in integer ticks.
The Bell bound is for expectations with common nonnegative integer weights.
It does not bound individual estimates from a finite experimental sample. -/
namespace TheoryGap
variable {T : Type}

/-- The fixed data and tolerance enter through ok. Costs may include residuals. -/
def Near (ok : T → Prop) (cost : T → Nat) (best : T) (d : Nat) (t : T) :=
  ok t ∧ cost t ≤ cost best + d

def Rival (ok : T → Prop) (cost : T → Nat) (apart : T → T → Prop) (d : Nat) (t : T) :=
  ∃ x y, Near ok cost t d x ∧ Near ok cost t d y ∧ apart x y

/-- The first resolvable pair need not include the cheapest hypothesis.
The lower bound and an attaining pair are hypotheses, not inferred data. -/
theorem gap_threshold (ok : T → Prop) (cost : T → Nat) (apart : T → T → Prop)
    (t : T) (g : Nat)
    (lb : ∀ x y, ok x → ok y → apart x y → cost t + g ≤ max (cost x) (cost y))
    (attained : Rival ok cost apart g t) (d : Nat) :
    Rival ok cost apart d t ↔ g ≤ d := by
  constructor
  · rintro ⟨x,y,⟨hx,cx⟩,⟨hy,cy⟩,hxy⟩
    have := lb x y hx hy hxy
    omega
  · intro gd
    obtain ⟨x,y,⟨hx,cx⟩,⟨hy,cy⟩,hxy⟩ := attained
    exact ⟨x,y,⟨hx,by omega⟩,⟨hy,by omega⟩,hxy⟩

theorem stable_winner (ok : T → Prop) (cost revised : T → Nat) (t : T)
    (b : Nat) (valid : ok t)
    (move : ∀ x, ok x → revised x ≤ cost x + b ∧ cost x ≤ revised x + b)
    (strict : ∀ x, ok x → x ≠ t → cost t + 2*b < cost x) :
    ∀ x, ok x → x ≠ t → revised t < revised x := by
  intro x hx hxt
  have := (move t valid).1
  have h := (move x hx).2
  have gap := strict x hx hxt
  omega

/-- For two labels the first bit decodes the identity. Any natural gap is possible. -/
def code (g : Nat) (t : Bool) := t :: List.replicate (if t then g else 0) false

theorem arbitrary_spacing (g : Nat) :
    (∀ t, (code g t).head? = some t) ∧
    (code g true).length = (code g false).length + g := by
  constructor
  · intro t
    rfl
  · simp [code, Nat.add_comm]

#print axioms gap_threshold
#print axioms stable_winner
#print axioms arbitrary_spacing

end TheoryGap

namespace Bell
def sign (a : Bool) : Int := if a then 1 else -1

/-- The response to a local setting is fixed given the latent state.
Arbitrarily complicated history and composition can be inside that state. -/
structure Strategy where
  a0 : Bool
  a1 : Bool
  b0 : Bool
  b1 : Bool

def S (s : Strategy) : Int :=
  sign s.a0 * (sign s.b0 + sign s.b1) + sign s.a1 * (sign s.b0 - sign s.b1)

theorem vertex (s : Strategy) : S s = 2 ∨ S s = -2 := by
  rcases s with ⟨a,b,c,d⟩
  cases a <;> cases b <;> cases c <;> cases d <;> decide

abbrev Ensemble := List (Nat × Strategy)
def weight : Ensemble → Int
  | [] => 0
  | (w,_) :: rest => (w : Int) + weight rest

def numerator : Ensemble → Int
  | [] => 0
  | (w,s) :: rest => (w : Int) * S s + numerator rest

/-- A single ensemble is used for *all four* pairs of settings. -/
theorem chsh (l : Ensemble) :
    -2 * weight l ≤ numerator l ∧ numerator l ≤ 2 * weight l := by
  induction l with
  | nil => decide
  | cons a rest ih =>
    obtain ⟨w,s⟩ := a
    rcases vertex s with e | e <;> simp only [weight, numerator, e, Int.mul_neg] <;> omega

/-- Unrestricted joint composition can be too permissive.
Given a fair r, each one-site response is fair in every setting pair. -/
def joint (x y r : Bool) : Bool × Bool := (r, r ^^ (x && y))

theorem uniform_marginals (x y : Bool) :
    (joint x y false).1 ≠ (joint x y true).1 ∧
    (joint x y false).2 ≠ (joint x y true).2 := by
  cases x <;> cases y <;> decide

def product (x y r : Bool) := sign (joint x y r).1 * sign (joint x y r).2

theorem exceeds_local (r : Bool) :
    product false false r + product false true r +
    product true false r - product true true r = 4 := by
  cases r <;> decide

#print axioms vertex
#print axioms chsh
#print axioms uniform_marginals
#print axioms exceeds_local

end Bell
