import Std
namespace Nesting

-- Twice the Dirichlet numerator, for one label and a row with no duplicates.
def pick (n : Nat) (a : Bool) := if a then 2*n+1 else 1
def bump (n : Nat) (a : Bool) := if a then n+1 else n

theorem swapFactor (n : Nat) (a b : Bool) :
    pick n a * pick (bump n a) b = pick n b * pick (bump n b) a ∧
    bump (bump n a) b = bump (bump n b) a := by
  cases a <;> cases b <;> simp [pick,bump]

-- A column carries the starting count and incidences in two adjacent rows.
abbrev Column := Nat × Bool × Bool
def numer : List Column → Nat
  | [] => 1
  | (n,a,b)::xs => (pick n a * pick (bump n a) b) * numer xs
def flip (c : Column) : Column := (c.1,c.2.2,c.2.1)

-- Equal-size batches have identical denominator products in either order.
-- A uniform baseline and the factors 16 per token also cancel.
theorem adjacent (xs : List Column) (n size : Nat) :
    let d := (16+2*n)^size * (16+2*(n+size))^size
    numer xs * d = numer (xs.map flip) * d := by
  suffices h : numer xs = numer (xs.map flip) by rw [h]
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rcases x with ⟨k,a,b⟩
    simp only [List.map,flip,numer]
    rw [(swapFactor k a b).1,ih]

-- A retained state is enough to predict its next value iff all microstates
-- it identifies have identical next retained values. Only reachable states
-- matter. A right inverse chooses one representative per reachable state.
variable {X Y : Type}
def Closed (u : X → X) (c : X → Y) :=
  ∀ x z, c x = c z → c (u x) = c (u z)

theorem exactStep (u : X → X) (c : X → Y) (rep : Y → X)
    (h : ∀ x, c (rep (c x)) = c x) :
    Closed u c ↔ ∃ v : Y → Y, ∀ x, c (u x) = v (c x) := by
  constructor
  · intro ok
    exact ⟨fun y => c (u (rep y)),fun x => ok x (rep (c x)) (h x).symm⟩
  · rintro ⟨v,hv⟩ x z e
    rw [hv x,hv z,e]

theorem compose {Z : Type} {u : X → X} {v : Y → Y} {w : Z → Z}
    {c : X → Y} {g : Y → Z} (h : ∀ x, c (u x) = v (c x))
    (k : ∀ y, g (v y) = w (g y)) :
    ∀ x, (g ∘ c) (u x) = w ((g ∘ c) x) := by
  intro x
  simp only [Function.comp_apply,h,k]

abbrev Sites := Int × Int × Int × Int
def shift : Sites → Sites | (a,b,c,d) => (d,a,b,c)
def blocks : Sites → Int × Int | (a,b,c,d) => (a+b,c+d)
def charge (x : Sites) := (blocks x).1 + (blocks x).2

theorem conservedButNotClosed :
    (∀ x, charge (shift x) = charge x) ∧ ¬ Closed shift blocks := by
  constructor
  · rintro ⟨a,b,c,d⟩
    simp only [charge,blocks,shift]
    omega
  · intro h
    have bad := h (1,-1,0,0) (0,0,0,0) (by decide)
    exact (by decide : blocks (shift (1,-1,0,0)) ≠ blocks (shift (0,0,0,0))) bad

#print axioms swapFactor
#print axioms adjacent
#print axioms exactStep
#print axioms compose
#print axioms conservedButNotClosed
end Nesting
