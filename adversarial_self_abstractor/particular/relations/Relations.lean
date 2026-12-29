import Std

/- Z/4Z. "support" is an indicator. With denominator 256 the structured
law has mass 4 * support at a tuple and the independent law has mass 1. -/
namespace Relations

abbrev D := Fin 4
def support (a b c d : D) : Nat :=
  if (a.val + d.val) % 4 = (b.val + c.val) % 4 then 1 else 0

def count (f : D → Nat) : Nat := f 0 + f 1 + f 2 + f 3

theorem allThree :
    ∀ a b c : D,
    count (fun j => support j a b c) = 1 ∧
    count (fun j => support a j b c) = 1 ∧
    count (fun j => support a b j c) = 1 ∧
    count (fun j => support a b c j) = 1 := by
  decide +kernel

theorem equalMass (f : D → Nat) (hf : count f = 1) :
    count (fun j => 4 * f j) = count (fun _ => 1) := by
  simp only [count] at *
  omega

/-- Per triple, on one completion a critic can get 4 structured cases
right. On each other completion it can get 1 independent case right. -/
def credit (s : Nat) (callReal : Bool) : Nat := if callReal then 4*s else 1

theorem optimum (f : D → Nat) (hf : count f = 1) (g : D → Bool) :
    count (fun j => credit (f j) (g j)) ≤ 7 ∧
    count (fun j => credit (f j) (decide (f j = 1))) = 7 := by
  simp only [count] at *
  constructor
  · have bound (j : D) : credit (f j) (g j) ≤ 3*f j + 1 := by
      have le : f j ≤ 1 := by
        have cases4 : ∀ z : D, z = 0 ∨ z = 1 ∨ z = 2 ∨ z = 3 := by decide
        rcases cases4 j with rfl|rfl|rfl|rfl <;> omega
      unfold credit
      split <;> omega
    have := bound 0
    have b := bound 1
    have c := bound 2
    have d := bound 3
    omega
  · simp only [credit, decide_eq_true_eq]
    repeat' split
    all_goals omega

theorem blind (f : D → Nat) (hf : count f = 1) (guess : Bool) :
    count (fun j => credit (f j) guess) = 4 := by
  cases guess
  · rfl
  · exact equalMass f hf

/-- A full relation reweighting with mass h on the unique completion and
mass m on each alternative preserves the marginal for h + 3*m fixed. -/
theorem keepMarginal (f : D → Nat) (hf : count f = 1) (h m : Nat) :
    count (fun j => if f j = 1 then h else m) = h + 3*m := by
  simp only [count] at *
  repeat' split
  all_goals omega

end Relations
#print axioms Relations.allThree
#print axioms Relations.equalMass
#print axioms Relations.optimum
#print axioms Relations.blind
#print axioms Relations.keepMarginal
